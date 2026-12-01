from typing import Dict, Optional, Tuple
from pathlib import Path

import copy
import timeit
import warnings
from tqdm import tqdm
import numpy as np
import torch
import pandas as pd

from huggingface_hub import hf_hub_download
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch_tracking.utils import get_max_cells, get_image_features, resize, clean_up_annotations, MODEL_MPP, scale_factor, spatial_adjacency, DISTANCE_THRESHOLD

from torch_tracking.model import GNNTrackingModel

class CellTracker:
    """Track nuclei across the frames of a time-lapse movie.

    Construct a tracker, give it a movie and its segmentation masks with
    :meth:`preprocess_movie`, then call :meth:`track_cells`. The tracked masks are in
    :attr:`y_tracked` and the lineage is returned by :meth:`get_lineage_dict`.

    Parameters
    ----------
    checkpoint_path : str, Path or None, optional
        Path to the checkpoint *file* holding the model weights, which is handed to
        ``torch.load``. When omitted, the published weights are fetched from HuggingFace
        into ``~/.deepcell/models/`` and that file is used. If a path is given but no file
        exists there, the published weights are used instead, so check the path when you
        mean to use your own checkpoint.
    device : str or None, optional
        The device used for inference: ``"cpu"`` (the default, so that inference never
        needs a GPU), ``"cuda"``, ``"cuda:<N>"`` for GPU number ``N``, or ``"mps"``.
    distance_threshold : int, optional
        Radius, in pixels at the model's 0.55 um/px resolution, within which cells are
        connected in the model's graph. Default is 89 (``utils.DISTANCE_THRESHOLD``),
        about 49 um. Training, inference and evaluation share this value.
    death : float, optional
        The cost of ending a track instead of continuing it. Continuing a track into a
        cell costs ``1 - P(same cell)``, so a track ends only when no cell is cheaper than
        this. Higher values make ends rarer. Must be below 1.0, the cost of continuing a
        track that has already divided. Default is 0.999.
    birth : float, optional
        The cost of starting a new track instead of continuing one, on the same scale as
        `death`. Higher values make births rarer. Must be below 1.0. Default is 0.999.
    division : float, optional
        The minimum daughter probability (the model's class 2) at which a newly appeared
        cell is attributed to a dividing parent. Lower values find more divisions at the
        cost of more false ones. Default is 0.5.
    track_length : int, optional
        The number of frames of each track's history shown to the model, taken from the
        frames before the one being tracked. A younger track is padded by repeating its
        most recent frame. Default is 8, the window the training data is built for;
        change the two together.
    mpp : float, optional
        The movie's resolution in microns per pixel. The movie is rescaled by
        ``mpp / 0.55`` to the resolution the model works at. Default is 0.55. Set it
        correctly for your microscope: a wrong value changes the scale of every cell the
        model sees and degrades accuracy.
    verbose : bool, optional
        Print progress messages. Default is True.
    checkpoint_dir : str, Path or None, optional
        Deprecated alias for `checkpoint_path`, kept so existing code still runs; passing
        it raises a ``DeprecationWarning``. It always took a file, despite its name.
        Unrelated to ``TrainingConfig.checkpoint_dir``, which is a directory.
    embedding_frames : int, optional
        How many frames are sent to the device at a time when computing cell embeddings.
        Smaller values use less device memory (peak memory is roughly proportional to
        it) and give identical results; the only cost is a little speed. Default is 8.

    Attributes
    ----------
    X : numpy.ndarray or None
        The movie, rescaled to the model's resolution. Set by :meth:`preprocess_movie`.
    y : numpy.ndarray or None
        The masks, rescaled to the model's resolution and relabeled as tracking
        proceeds. Set by :meth:`preprocess_movie`.
    y_tracked : numpy.ndarray or None
        The tracked masks, at the movie's original resolution: the same integer marks the
        same cell in every frame. Set by :meth:`track_cells`.
    tracks : dict
        Internal record of every track, populated by :meth:`track_cells`. Use
        :meth:`get_lineage_dict` for the exported form.
    features : dict or None
        The per-cell embeddings and centroids computed by :meth:`preprocess_movie`.
    tracking_model : GNNTrackingModel
        The model used for inference, with the checkpoint's weights loaded.
    checkpoint_path : str or Path
        The checkpoint file the weights were loaded from.

    Raises
    ------
    ValueError
        If `birth` or `death` is 1.0 or above, if `embedding_frames` is below 1, or if
        both `checkpoint_path` and `checkpoint_dir` are given.

    Examples
    --------
    >>> from torch_tracking.example_data import load_example_movie
    >>> from torch_tracking.tracker import CellTracker
    >>> movie = load_example_movie()
    >>> tracker = CellTracker(mpp=movie.mpp, verbose=False)
    >>> tracker.preprocess_movie(movie=movie.X, annotation=movie.y)
    >>> tracker.track_cells()
    >>> tracker.y_tracked.shape == movie.y.shape
    True
    >>> lineage = tracker.get_lineage_dict()
    """
    def __init__(
        self,
        checkpoint_path = None,
        device = None,
        distance_threshold: int = DISTANCE_THRESHOLD,
        death: float = 0.999,
        birth: float = 0.999,
        division: float = 0.5,
        track_length: int = 8,
        mpp = 0.55,
        verbose=True,
        checkpoint_dir = None,
        embedding_frames: int = 8,
    ):
        # `checkpoint_dir` is the old name for `checkpoint_path`. It always took a file,
        # despite its name, and is kept as a deprecated alias so existing code still runs.
        if checkpoint_dir is not None:
            if checkpoint_path is not None:
                raise ValueError(
                    'Pass either `checkpoint_path` or the deprecated `checkpoint_dir`, '
                    'not both.'
                )
            warnings.warn(
                '`checkpoint_dir` is deprecated and will be removed; use '
                '`checkpoint_path`. It never named a directory - it is passed to '
                '`torch.load` as a file path.',
                DeprecationWarning,
                stacklevel=2,
            )
            checkpoint_path = checkpoint_dir

        
        # Birth and death are costs in an assignment problem where continuing a track
        # that has already divided costs 1.0. At or above that, ending or restarting is
        # no cheaper than continuing a divided track, and the preference for ending it
        # that the division logic relies on disappears.
        for name, value in (('birth', birth), ('death', death)):
            if not value < 1.0:
                raise ValueError(
                    f'`{name}` must be below 1.0, the cost of continuing a track that '
                    f'has already divided. Got {value}.'
                )
        
        # Store model and config
        if device is None:
            self.device = 'cpu'
        else:
            self.device = device
        
        self.distance_threshold = distance_threshold
        self.appearance_dim = 32
        self.death = death
        self.birth = birth
        self.division = division
        self.dtype = 'float32'
        self.track_length = track_length
        if embedding_frames < 1:
            raise ValueError(f'`embedding_frames` must be at least 1. Got {embedding_frames}.')
        self.embedding_frames = embedding_frames
        self.tracks = {}
        self.model_mpp = MODEL_MPP
        self.scale_factor = scale_factor(mpp, self.model_mpp)
        self.verbose = verbose

        # Tracking state
        self.a_matrix = []
        self.c_matrix = []
        self.assignments = []
        
        # Format config
        self.channel_axis = -1
        self.time_axis = 0
        self.n_batch = 1
        if self.verbose:
            print("Initializing model...")

        self.tracking_model = GNNTrackingModel(
                        graph_layer='gat', 
                        data_format='channels_last',
                        encoder_dim=64,
                        n_layers=2,
                        crop_size=self.appearance_dim,
                    )
        
        if (checkpoint_path is None) or not (Path(checkpoint_path).is_file()):
            
            hf_hub_download(repo_id='vanvalenlab/torch-tracking', 
                            filename='torch-tracking_2026-11-09.pt',
                            local_dir=Path.home() / '.deepcell/models')
            checkpoint_path = Path.home() / '.deepcell/models/torch-tracking_2026-11-09.pt'

        self.checkpoint_path = checkpoint_path
        checkpoint = torch.load(checkpoint_path, map_location=self.device)['model_state_dict']

        self.tracking_model.load_state_dict(checkpoint)  
        self.tracking_model.eval().to(self.device)

        ## Setup placeholder values
        self.X = None
        self.y = None
        self.y_tracked = None
        self.features = None
        self.relabel_map: Dict[int, Dict[int, int]] = {}

        # ID mappings (accounting for 0-indexing vs 1-based labels)
        self.id_to_idx = {}  # cell_id -> index in feature arrays
        self.idx_to_id = {}  # (frame, idx) -> cell_id

        if self.verbose:
            print()
            print("Model initialized.")

    def preprocess_movie(self,
                         movie,
                         annotation):
        """Ingest the movie, resize, extract features, and embeddings.

        Args:
            movie (ndarray[np.float32]): Time lapse image with shape (T, H, W, C) 
                where T is the frames dimension
                H and W are the spatial dimension
                C is the number of channels (should always be 1)

            annotation (ndarray[np.int]): Time lapse image of the 
                corresponding nuclear masks to the input movie
                Must be the same shape as the time lapse image 
                except for the final dimension.

        Returns:
            None
        """
        # Validate inputs
        if len(movie.shape) != 4 or len(annotation.shape) != 4:
            raise ValueError(
                f'Input data and labels must be rank 4 (frames, x, y, channels). '
                f'Got rank {len(movie.shape)} (X) and rank {len(annotation.shape)} (y).'
            )
        
        if movie.shape[:-1] != annotation.shape[:-1]:
            raise ValueError(
                f'Input data and labels should have same shape except channels. '
                f'Got {movie.shape} and {annotation.shape}'
            )
        
        if self.verbose:
            print("Processing data and generating embeddings...")

        # Store data
        self.X = copy.copy(movie)
        self._clean_labels(annotation)

        # Keep a copy of the cleaned labels at original resolution, before resizing
        self.y_original = copy.copy(self.y)

        # Rescale if needed
        new_shape = (int(self.X.shape[1]*self.scale_factor), int(self.X.shape[2] * self.scale_factor))
        self.X = resize(self.X, new_shape)
        self.y = resize(self.y, new_shape, labeled_image=True)

        # Extract features and compute embeddings
        adj_matrices, appearances, morphologies, centroids = self._extract_features()
        
        embeddings = self._compute_embeddings(
            appearances, morphologies, centroids, adj_matrices
        )
        
        # Store features (immutable after initialization)
        self.features = {
            'embedding': embeddings,
            'centroid': centroids.squeeze(0),
        }

        if self.verbose:
            print('Embeddings generated. Ready to track.')

    def reset_state(self):
        self.tracks = {}
        self.a_matrix = []
        self.c_matrix = []
        self.assignments = []
        self.X = None
        self.y = None
        self.y_tracked = None
        self.features = None
        self.id_to_idx = {}
        self.idx_to_id = {}
        self.relabel_map: Dict[int, Dict[int, int]] = {}
        torch.cuda.empty_cache()
        
    def _clean_labels(self, annotation):
        """Store a copy of `annotation` as `self.y`, with every cell given a unique label.

        `clean_up_annotations` relabels each frame so that no label is shared by two
        cells anywhere in the movie. Without this, two unrelated cells that happen to
        carry the same label in different frames would collide in the tracker's lookups.
        """
        self.y = copy.copy(annotation)
        self.y = clean_up_annotations(self.y)
    
    def _get_frame(self, tensor: np.ndarray, frame: int) -> np.ndarray:
        """Return one frame of a time-first array (frames on axis 0)."""
        return tensor[frame]
    
    def _get_cells_in_frame(self, frame: int) -> list:
        """Return the labels of the cells in a frame, without the background label 0."""
        cells = np.unique(self._get_frame(self.y, frame))
        cells = np.delete(cells, np.where(cells == 0))  # remove background
        return cells.tolist()
    
    def _extract_features(self) -> Tuple[np.ndarray, ...]:
        """Extract appearance, morphology, centroid, and adjacency features.

        For every frame, `get_image_features` gives each cell's appearance crop, its
        morphology (area, perimeter, eccentricity) and its centroid. The adjacency matrix
        connects cells closer than `distance_threshold`, by the rule the training
        dataloader also uses (`utils.spatial_adjacency`), which never connects padding.

        Every frame is padded with zeros to the largest number of cells in any frame, so
        the arrays keep one shape for the whole movie. This also builds `id_to_idx` and
        `idx_to_id`, which translate between a cell's label in a frame and its position
        in these padded arrays; the rest of tracking relies on them.

        Returns:
            adj_matrices: (T, max_cells, max_cells) normalized adjacency matrices
            appearances: (T, max_cells, H, W, C) appearance crops
            morphologies: (T, max_cells, 3) morphological features
            centroids: (T, max_cells, 2) centroid positions
        """
        max_cells = get_max_cells(self.y)
        n_frames = self.X.shape[self.time_axis]
        n_channels = self.X.shape[self.channel_axis]

        # if self.norm:
        #     self.X = histogram_normalization(self.X, data_format='channels_last')

        # Initialize feature arrays
        appearances = np.zeros(
            (self.n_batch, n_frames, max_cells, self.appearance_dim, self.appearance_dim, n_channels),
            dtype=np.float32
        )
        morphologies = np.zeros((self.n_batch, n_frames, max_cells, 3), dtype=np.float32)
        centroids = np.zeros((self.n_batch, n_frames, max_cells, 2), dtype=np.float32)
        adj_matrices = np.zeros((self.n_batch, n_frames, max_cells, max_cells), dtype=np.float32)

        # Extract features for each frame
        for batch in range(self.n_batch):
            
            for frame in range(n_frames):
                frame_features = get_image_features(
                    self.X[frame],
                    self.y[frame],
                    appearance_dim=self.appearance_dim,
                )
                
                # Build ID mappings
                for cell_idx, cell_id in enumerate(frame_features['labels']):
                    self.id_to_idx[(frame, int(cell_id))] = cell_idx 
                    self.idx_to_id[(frame, cell_idx)] = int(cell_id)

                # Store features
                num_tracks = len(frame_features['labels'])
                centroids[batch, frame, :num_tracks] = frame_features['centroids']
                morphologies[batch, frame, :num_tracks] = frame_features['morphologies']
                appearances[batch, frame, :num_tracks] = frame_features['appearances']
                
                # Spatial graph by the rule shared with the training dataloader,
                # which excludes padded nodes.
                adj_matrices[batch, frame] = spatial_adjacency(
                    centroids[batch, frame],
                    morphologies[batch, frame],
                    self.distance_threshold,
                )
        return adj_matrices, appearances, morphologies, centroids

    @torch.no_grad()
    def _compute_embeddings(
        self,
        appearances: np.ndarray,
        morphologies: np.ndarray,
        centroids: np.ndarray,
        adj_matrices: np.ndarray
    ) -> np.ndarray:
        """Compute embeddings using the GNN neighborhood encoder.

        The movie is encoded `embedding_frames` frames at a time: only that slice is
        copied to the device, and its result is brought back to host memory before the
        next slice starts. Each frame's embedding depends on that frame alone (the model
        is in eval mode), so the slicing changes memory use but not the values.

        The embeddings are computed once, here, for the whole movie, and reused at every
        frame of tracking: per frame, the model is only asked to score tracks against
        cells (`inference_forward`), never to re-embed the history.

        Args:
            appearances: (B, T, N, H, W, C) appearance features
            morphologies: (B, T, N, 3) morphology features
            centroids: (B, T, N, 2) centroid positions
            adj_matrices: (B, T, N, N) adjacency matrices

        Returns:
            embeddings: (T, N, embedding_dim) cell embeddings
        """
        n_frames = appearances.shape[1]
        chunks = []
        for start in range(0, n_frames, self.embedding_frames):
            sl = slice(start, start + self.embedding_frames)
            embeddings_t, _ = self.tracking_model.get_embeddings(
                appearances=torch.from_numpy(appearances[:, sl]).float().to(self.device),
                morphologies=torch.from_numpy(morphologies[:, sl]).float().to(self.device),
                centroids=torch.from_numpy(centroids[:, sl]).float().to(self.device),
                adj_matrices=torch.from_numpy(adj_matrices[:, sl]).float().to(self.device),
            )
            chunks.append(embeddings_t.cpu().numpy())

        # Join along time, then remove the batch dimension
        return np.concatenate(chunks, axis=1).squeeze(0)

    def _validate_feature_name(self, feature_name: str):
        """Validate that feature name exists."""
        if feature_name not in self.features:
            raise ValueError(
                f'{feature_name} is invalid. Use one of: {list(self.features.keys())}'
            )
    
    def _get_feature(self, frame: int, cell_id: int, feature_name: str = 'embedding') -> np.ndarray:
        """Return one cell's `embedding` or `centroid`, found through `id_to_idx`."""
        self._validate_feature_name(feature_name)
        cell_idx = self.id_to_idx[(frame, cell_id)]
        return self.features[feature_name][frame, cell_idx, :]
    
    def _get_frame_features(self, frame: int, feature_name: str = 'embedding') -> Dict[int, np.ndarray]:
        """Return {cell label: feature} for every cell in a frame, through `id_to_idx`."""
        self._validate_feature_name(feature_name)
        
        cells_in_frame = self._get_cells_in_frame(frame)
        frame_features = {}
        
        for cell_id in cells_in_frame:
            frame_features[cell_id] = self._get_feature(frame, cell_id, feature_name)
        return frame_features
    
    def _create_new_track(self, frame: int, old_label: int) -> int:
        """Start a track from one cell and return its track number.

        This is the only place track numbers are assigned: the next number is one more
        than the highest in use, so numbers run 0, 1, 2, ... and are never reused.
        Callers take the number from the return value rather than deriving it again.

        The track's exported label is its number plus one (0 is background). The new
        entry holds `label`, `frames`, `frame_labels`, `daughters`, `capped`,
        `frame_div`, `parent`, `embedding` and `centroid`. The cell's relabeling, from
        `old_label` to the track's label, is recorded in `relabel_map`; the masks
        themselves are relabeled once, at the end of `track_cells`.
        """
        track_id = max(self.tracks) + 1 if self.tracks else 0
        new_label = track_id + 1

        embedding = self._get_feature(frame, old_label, feature_name='embedding')
        centroid = self._get_feature(frame, old_label, feature_name='centroid')
        embedding = np.expand_dims(embedding, axis=0)
        centroid = np.expand_dims(centroid, axis=0)

        self.tracks[track_id] = {
            'label': new_label,
            'frames': [frame],
            'frame_labels': [old_label],
            'daughters': [],
            'capped': False,
            'frame_div': None,
            'parent': None,
            'embedding': embedding,
            'centroid': centroid
        }

        self.relabel_map.setdefault(frame, {})[old_label] = new_label
        return track_id

    def _initialize_tracks(self):
        """Start one track for each cell in frame 0. Every later frame links to these."""
        frame = 0
        cell_ids = self._get_cells_in_frame(frame)
        
        for cell_id in cell_ids:
            self._create_new_track(frame, cell_id)
        
    def _fetch_tracked_features(
        self,
        before_frame: Optional[int] = None,
        feature_name: str = 'embedding'
    ) -> Dict[int, np.ndarray]:
        """Get feature history for all active tracks.

        Each track contributes its most recent `track_length` frames before
        `before_frame`. A younger track is padded by repeating its most recent frame, so
        every history has the same length.

        Args:
            before_frame: Only include frames before this
            feature_name: Which feature to fetch
        
        Returns:
            Dictionary mapping track number -> feature array of shape
            (track_length, feature_dim). Keys are track numbers, never positions in this
            iteration: a track with no frame before `before_frame` is simply absent, and
            every other key still names the track whose history it holds.
        """
        self._validate_feature_name(feature_name)
        
        if before_frame is None:
            before_frame = self.X.shape[self.time_axis] + 1
        
        # Get valid frames for each track
        track_valid_frames = (
            (n, [f for f in d['frames'] if f < before_frame])
            for n, d in self.tracks.items()
        )
        tracks_with_frames = [(n, f) for n, f in track_valid_frames if len(f) > 0]
        
        # Fetch features with padding if needed
        tracked_features = {}
        for n, valid_frames in tracks_with_frames:
            frame_dict = {frame: j for j, frame in enumerate(valid_frames)}
            frames = valid_frames[-self.track_length:]
            
            # Pad if not enough history
            if len(frames) != self.track_length:
                num_missing = self.track_length - len(frames)
                frames = frames + [frames[-1]] * num_missing
            
            # Get feature data
            fetched = self.tracks[n][feature_name][[frame_dict[f] for f in frames]]
            tracked_features[n] = fetched
        return tracked_features
    
    def _build_cost_matrix(self, assignment_matrix: np.ndarray) -> np.ndarray:
        """Build full cost matrix from assignment matrix.
        
        Cost matrix structure:
        ┌──────────────────┬─────────────┐
        │  Assignment      │   Death     │
        │  (tracks x cells)│ (tracks x   │
        │                  │  tracks)    │
        ├──────────────────┼─────────────┤
        │  Birth           │   Mordor    │
        │  (cells x cells) │ (cells x    │
        │                  │  tracks)    │
        └──────────────────┴─────────────┘
        
        Lower cost means more likely to be chosen. The four parts:

        - Assignment (top left): the model's linking cost for each track and cell.
        - Death (top right): `self.death` on the diagonal, 1.0 elsewhere, so a track
          can end rather than be forced onto a cell.
        - Birth (bottom left): `self.birth` on the diagonal, 1.0 elsewhere, so a cell
          can start a new track.
        - Mordor (bottom right): the transpose of the assignment block, a standard
          device that keeps the square problem solvable. No real assignment is ever made
          in it.

        Args:
            assignment_matrix: (num_tracks, num_cells) linking costs
        
        Returns:
            cost_matrix: (num_tracks+num_cells, num_tracks+num_cells)
        """
        num_tracks, num_cells = assignment_matrix.shape
        size = num_tracks + num_cells
        cost_matrix = np.zeros((size, size), dtype=self.dtype)
        
        # Top-left: Assignment costs
        cost_matrix[:num_tracks, :num_cells] = assignment_matrix
        
        # Bottom-left: Birth costs (diagonal = self.birth, rest = 1)
        birth_diagonal = np.array([self.birth] * num_cells)
        birth_matrix = np.zeros((num_cells, num_cells), dtype=self.dtype)
        birth_matrix = np.diag(birth_diagonal) + np.ones(birth_matrix.shape)
        birth_matrix = birth_matrix - np.eye(num_cells)
        cost_matrix[num_tracks:, 0:num_cells] = birth_matrix
        
        # Top-right: Death costs (diagonal = self.death, rest = 1)
        death_matrix = np.ones((num_tracks, num_tracks), dtype=self.dtype)
        death_matrix = self.death * np.eye(num_tracks) + death_matrix
        death_matrix = death_matrix - np.eye(num_tracks)
        cost_matrix[0:num_tracks, num_cells:] = death_matrix
        
        # Bottom-right: Mordor (transpose of assignment)
        cost_matrix[num_tracks:, num_cells:] = assignment_matrix.T
        return cost_matrix
    
    @torch.no_grad()
    def _get_cost_matrix(self, frame: int) -> Tuple[np.ndarray, Dict]:
        """Build cost matrix for assigning cells in current frame.

        Scores every track's history against every cell of `frame` with the model's
        `inference_forward`, which returns three class probabilities per pair. The
        linking cost is `1 - P(same cell)`, class 1. A capped track (one that has already
        divided) costs 1.0 to every cell, so it is never continued. The result is wrapped
        into the full matrix by `_build_cost_matrix`.

        Args:
            frame: Current frame index
        
        Returns:
            cost_matrix: Full cost matrix for LAP
            predictions_dict: Dict with predictions and track IDs
        """
        # Prepare inputs for inference branch
        # Get embeddings for tracked cells (history)
        current_embeddings = self._fetch_tracked_features(
            before_frame=frame, feature_name='embedding'
        )
        current_centroids = self._fetch_tracked_features(
            before_frame=frame, feature_name='centroid'
        )
        
        # Get embeddings for current frame cells
        future_embeddings = self._get_frame_features(frame, 'embedding')
        future_centroids = self._get_frame_features(frame, 'centroid')
        
        # The tracks being scored, in cost-matrix row order. Row r is track
        # relevant_tracks[r]; this list is the only mapping from rows to track numbers.
        relevant_tracks = list(current_embeddings)
        
        # Convert to arrays, rows in that same order
        current_emb_arr = np.stack([current_embeddings[n] for n in relevant_tracks], axis=1)
        current_cent_arr = np.stack([current_centroids[n] for n in relevant_tracks], axis=1)
        future_emb_arr = np.stack([v for k,v in future_embeddings.items()], axis=0)
        future_cent_arr = np.stack([v for k,v in future_centroids.items()], axis=0)
        
        # Add time and batch dimensions
        current_emb_arr = np.expand_dims(current_emb_arr, axis=0)  # (1, T, N, D)
        current_cent_arr = np.expand_dims(current_cent_arr, axis=0)  # (1, T, N, 2)
        future_emb_arr = np.expand_dims(future_emb_arr, axis=0)  # (1, M, D)
        future_emb_arr = np.expand_dims(future_emb_arr, axis=0)  # (1, 1, M, D)
        future_cent_arr = np.expand_dims(future_cent_arr, axis=0)  # (1, M, 2)
        future_cent_arr = np.expand_dims(future_cent_arr, axis=0)  # (1, 1, M, 2)
        
        # Convert to tensors
        current_emb_t = torch.from_numpy(current_emb_arr).float().to(self.device)
        current_cent_t = torch.from_numpy(current_cent_arr).float().to(self.device)
        future_emb_t = torch.from_numpy(future_emb_arr).float().to(self.device)
        future_cent_t = torch.from_numpy(future_cent_arr).float().to(self.device)
        
        # Run inference
        t = timeit.default_timer()
        predictions = self.tracking_model.inference_forward(
            current_emb_t, current_cent_t,
            future_emb_t, future_cent_t,
            return_logits=False
        )
        
        # Extract probabilities: (1, 1, N, M, 3) -> (N, M, 3)
        predictions = predictions[0, 0].cpu().numpy()
        
        # Classes are ordered (different, same, daughter) = (0, 1, 2), fixed by the training
        # targets. Linking cost = 1 - P(same cell), so it comes from class 1.
        assignment_matrix = 1 - predictions[..., 1]
        
        # Set high cost for capped tracks (already divided)
        for row, track_id in enumerate(relevant_tracks):
            if self.tracks[track_id]['capped']:
                assignment_matrix[row, :] = 1.0
        
        # Store predictions for division detection
        self.a_matrix.append(predictions)
        
        # Build full cost matrix
        cost_matrix = self._build_cost_matrix(assignment_matrix)
        self.c_matrix.append(cost_matrix)
        
        
        predictions_dict = {
            'predictions': predictions,
            'track_ids': relevant_tracks
        }
        return cost_matrix, predictions_dict
    
    def _update_tracks(self, assignments: np.ndarray, frame: int, predictions: Dict):
        """Update tracks based on LAP solution.

        A cell assigned to an existing track's row is appended to that track. A cell
        assigned to a birth row starts a new track, and `_get_parent` then asks whether
        it is a daughter of a dividing track.

        After all assignments, every track with daughters is capped (it has divided). If
        the solver also continued a capped parent into a cell of this frame, that cell is
        moved into a new daughter track of its own. A parent may have more than two
        daughters: multipolar divisions occur in the data. If moving the cell would
        leave the parent with no frames, this raises rather than leave an empty track.

        Args:
            assignments: (K, 2) array of (row, cell_idx) assignments, where row indexes
                the cost matrix. Rows below len(predictions['track_ids']) are existing
                tracks, resolved through that list; later rows are birth rows.
            frame: Current frame
            predictions: Dict with prediction probabilities and track IDs
        """
        cells_in_frame = self._get_cells_in_frame(frame)
        
        self.assignments.append(assignments)
        
        track_ids = predictions['track_ids']
        
        # Process each assignment
        for row, cell_idx in assignments:
            # Map cell index to cell ID
            try:
                cell_id = cells_in_frame[cell_idx]
            except IndexError:
                # Cell died or shadow assignment
                continue
            
            # Get features for this cell
            cell_embedding = self._get_feature(frame, cell_id, 'embedding')
            cell_centroid = self._get_feature(frame, cell_id, 'centroid')
            cell_embedding = np.expand_dims(cell_embedding, axis=0)
            cell_centroid = np.expand_dims(cell_centroid, axis=0)
            
            if row < len(track_ids):
                # Add to existing track; the row is a position, so resolve the number
                track_idx = track_ids[row]
                self.tracks[track_idx]['frames'].append(frame)
                self.tracks[track_idx]['frame_labels'].append(cell_id)
                self.tracks[track_idx]['embedding'] = np.concatenate([
                    self.tracks[track_idx]['embedding'], cell_embedding
                ], axis=0)
                self.tracks[track_idx]['centroid'] = np.concatenate([
                    self.tracks[track_idx]['centroid'], cell_centroid
                ], axis=0)
                
                # Update labels
                track_label = track_idx + 1
                self.relabel_map.setdefault(frame, {})[cell_id] = track_label


            
            else:
                # Create new track (birth)
                new_track_id = self._create_new_track(frame, cell_id)
                
                # Check for parent (division detection)
                parent = self._get_parent(frame, cell_id, predictions)
                if parent is not None:

                    self.tracks[new_track_id]['parent'] = parent
                    self.tracks[parent]['daughters'].append(new_track_id)
                else:
                    self.tracks[new_track_id]['parent'] = None
                        
        # Handle divided cells that were incorrectly assigned
        for track_id in list(self.tracks):
            if not self.tracks[track_id]['daughters']:
                continue
            
            # Cap tracks for divided cells
            if not self.tracks[track_id]['capped']:
                self.tracks[track_id]['frame_div'] = int(frame)
                self.tracks[track_id]['capped'] = True
            
            # Check if this track was assigned in current frame
            try:
                frame_idx = self.tracks[track_id]['frames'].index(frame)
            except ValueError:
                continue
            
            # A track must always keep at least one frame: its history, its cost-matrix
            # row and its lineage entry are all derived from its frames. Refuse before
            # changing anything rather than leave an empty track that still has a number.
            if len(self.tracks[track_id]['frames']) == 1:
                raise RuntimeError(
                    f"Division handling would remove the only frame ({frame}) of track "
                    f"{track_id} (label {self.tracks[track_id]['label']}), leaving it "
                    f"empty. A track must keep at least one frame."
                )
            
            # Create new track for this cell
            old_label = self.tracks[track_id]['frame_labels'][-1]
            
            new_track_id = self._create_new_track(frame, old_label)
            self.tracks[new_track_id]['parent'] = track_id
            
            # Remove from old track
            del self.tracks[track_id]['frames'][frame_idx]
            del self.tracks[track_id]['frame_labels'][frame_idx]
            self.tracks[track_id]['embedding'] = np.delete(
                self.tracks[track_id]['embedding'], frame_idx, axis=0
            )
            self.tracks[track_id]['centroid'] = np.delete(
                self.tracks[track_id]['centroid'], frame_idx, axis=0
            )
            self.tracks[track_id]['daughters'].append(new_track_id)
            

    def _apply_relabel_map(self, y_raw: np.ndarray) -> np.ndarray:
        """Relabel a (T, H, W, 1) raw-label volume using self.relabel_map."""
        y_final = np.zeros_like(y_raw)
        for frame in range(y_raw.shape[0]):
            mapping = self.relabel_map.get(frame, {})
            frame_arr = y_raw[frame, ..., 0]
            if not mapping:
                y_final[frame, ..., 0] = frame_arr
                continue
            max_label = int(frame_arr.max())
            lut = np.arange(max_label + 1, dtype=frame_arr.dtype)
            for old, new in mapping.items():
                if old <= max_label:
                    lut[old] = new
            y_final[frame, ..., 0] = lut[frame_arr]
        return y_final

    def _get_parent(self, frame: int, cell_id: int, predictions: Dict) -> Optional[int]:
        """Find parent track for a cell (division detection).

        Among the tracks that have not already divided, return the one whose daughter
        probability (class 2) for this cell is highest, if it exceeds `self.division`.
        A track that begins in this same frame is never chosen, so a newly appeared
        sibling cannot be named its sister's parent.

        Args:
            frame: Frame where cell appears
            cell_id: Cell label in frame
            predictions: Dict with prediction probabilities
        
        Returns:
            parent_id: Track ID of parent, or None if no parent
        """
        parent_id = None
        max_prob = self.division
        
        track_ids = predictions['track_ids']
        preds = predictions['predictions']
        
        # `row` is a position in the prediction array; `track_id` is the track's number.
        for row, track_id in enumerate(track_ids):
            # Skip capped tracks
            if self.tracks[track_id]['capped']:
                continue
            
            for cell_idx in range(preds.shape[1]):
                curr_cell_id = self.idx_to_id[(frame, cell_idx)]
                
                if curr_cell_id == cell_id:
                    # Don't call newly-appeared sibling a parent
                    if self.tracks[track_id]['frames'] == [frame]:
                        continue
                    
                    # Check daughter probability (class 2)
                    prob = preds[row, cell_idx, 2]
                    
                    if prob > max_prob:
                        parent_id = track_id
                        max_prob = prob
        return parent_id
    
    def _track_frame(self, frame: int):
        """Track one frame: build the cost matrix, solve it, and update the tracks.

        The assignment is solved with `scipy.optimize.linear_sum_assignment` (the
        Hungarian algorithm), which picks the pairing with the lowest total cost.
        """
        # Get cost matrix and predictions
        cost_matrix, predictions = self._get_cost_matrix(frame)
        
        # Solve LAP with Hungarian algorithm
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        assignments = np.stack([row_ind, col_ind], axis=1)
        
        # Update tracks based on solution
        self._update_tracks(assignments, frame, predictions)
    
    def track_cells(self):
        """Track all cells across all frames."""        
        # Initialize from first frame
        self._initialize_tracks()
        
        # Track remaining frames
        num_frames = self.X.shape[self.time_axis]

        for frame in tqdm(range(1, num_frames), leave=False):
            self._track_frame(frame)
        
        # single relabel pass at the very end
        self.y_tracked = self._apply_relabel_map(self.y_original).astype('int32')
        self.y = self._apply_relabel_map(self.y)
        self.y_original = self._apply_relabel_map(self.y_original)

    def _track_review_dict(self) -> Dict:
        """Package the tracks, `X`, `y` and `y_tracked` into one dict, for inspection.

        Track numbers in `daughters` and `parent` are shifted to exported labels (number
        plus one). Used by the evaluation harness to write comparison GIFs.
        """
        def process(key, track_item):
            if track_item is None:
                return track_item
            if key == 'daughters':
                return [x + 1 for x in track_item]
            if key == 'parent':
                return track_item + 1 if track_item is not None else None
            return track_item
        
        track_keys = ['label', 'frames', 'daughters', 'capped', 'frame_div', 'parent']
        return {
            'tracks': {
                track['label']: {key: process(key, track[key]) for key in track_keys}
                for _, track in self.tracks.items()
            },
            'X': self.X,
            'y': self.y,
            'y_tracked': self.y_tracked
        }
    
    def dataframe(self, **kwargs) -> pd.DataFrame:
        """Export tracks to pandas DataFrame.
        
        Args:
            **kwargs: Optional columns (cell_type, set, part, montage)
        
        Returns:
            DataFrame with track information
        """
        extra_columns = ['cell_type', 'set', 'part', 'montage']
        track_columns = ['label', 'daughters', 'frame_div']
        
        # Validate kwargs
        incorrect_args = set(kwargs) - set(extra_columns)
        if incorrect_args:
            raise ValueError(f'Invalid argument: {incorrect_args.pop()}')
        
        # Filter extra columns
        extra_columns = [c for c in extra_columns if c in kwargs]
        extra_column_vals = [kwargs[c] for c in extra_columns]
        
        # Build dataframe
        data = []
        for _, track in self.tracks.items():
            row = extra_column_vals + [track[c] for c in track_columns]
            data.append(row)
        
        df = pd.DataFrame(data, columns=extra_columns + track_columns)
        
        # Convert daughter track IDs to labels
        df['daughters'] = df['daughters'].apply(
            lambda d: [self.tracks[x]['label'] for x in d]
        )
        return df
    
    def _get_assignment_matrix(self):

        n_frames = len(self.a_matrix)
        max_cells = max(arr.shape[0] for arr in self.a_matrix)
        max_tracks = max(arr.shape[1] for arr in self.a_matrix)

        max_dim = max(max_cells, max_tracks)

        assignment_matrix = np.zeros(((n_frames,) + (max_dim, max_dim, 3)))

        for idx, frame in enumerate(self.a_matrix):
            assignment_matrix[(idx,), :frame.shape[0], :frame.shape[1], :] = frame
        return assignment_matrix

    def _get_assignments(self):

        n_frames = len(self.assignments)
        max_cells = max(arr.shape[0] for arr in self.assignments)
        max_tracks = max(arr.shape[1] for arr in self.assignments)

        max_dim = max(max_cells, max_tracks)

        assignment_matrix = np.zeros(((n_frames,) + (max_dim, 2)))

        for idx, frame in enumerate(self.assignments):
            assignment_matrix[(idx,), :frame.shape[0], :frame.shape[1]] = frame
        return assignment_matrix
    
    def get_lineage_dict(self) -> Dict:
        """Export lineage in standard format for .trk files."""
        lineage = {}
        
        for _, track in self.tracks.items():
            label = track['label']
            lineage[label] = {
                'label': label,
                'frames': track['frames'],
                'parent': track['parent'] + 1 if track['parent'] is not None else None,
                'daughters': [self.tracks[d]['label'] for d in track['daughters']],
                'frame_div': track['frame_div'],
                'capped': track['capped']
            }

        return lineage
    