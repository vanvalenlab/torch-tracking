{{ name | escape | underline}}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}

   {% block methods %}
   .. automethod:: __init__

   {% if methods %}
   .. rubric:: {{ _('Methods') }}

   .. autosummary::
      :toctree:
      :template: autosummary/method.rst
   {#- Only methods the class defines itself: inherited ones (for example every
       torch.nn.Module method on the model) belong to their own library's docs. #}
   {% for item in methods %}
       {% if item != "__init__" and item not in inherited_members %}
          ~{{ name }}.{{ item }}
       {% endif %}
   {%- endfor %}
   {% endif %}
   {% endblock %}
