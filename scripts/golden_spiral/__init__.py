"""golden_spiral — the unraveling golden-spiral sculpture (work in progress).

Phase 1 (this package) is about *figuring out the maths*: :mod:`spiral` holds the
pure geometry and :mod:`plot_explore` renders diagnostic plots.  Later phases will
sit the layer/mesh pipeline (``sculpture/``) on top of the same :mod:`spiral` math.

See :mod:`spiral` for the model: a golden (logarithmic) spiral over ``theta`` in
``[0, 4*pi]`` treated as an inextensible wire of length ``P`` that unravels — a
parameter ``p`` in ``[0, 1]`` straightens the inner ``p`` fraction of arc length
into a tangent line while the outer ``(1 - p)`` stays spiral; the total length is
always ``P`` and the ``theta = 4*pi`` end stays anchored.
"""
