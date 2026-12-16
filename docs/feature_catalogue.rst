Feature catalogue
=================

Browse every documented feature with search and filters (domain, category,
implementation, and type). Feature names link to their source definitions on
GitHub when available.

.. feature-catalogue::

Sources
-------

* **FANTASTIC**: Müllensiefen, D. (2009). Feature ANalysis Technology Accessing STatistics (In a Corpus): Technical Report v1.5
* **jSymbolic**: McKay, C., Cumming, J., & Fujinaga, I. (2018). jSymbolic 2.2: Extracting Features from Symbolic Music for use in Musicological and MIR Research. Proceedings of the 19th International Society for Music Information Retrieval Conference, 348–354.
* **IDyOM**: Pearce, M. T. (2005). The construction and evaluation of statistical models of melodic structure in music perception and composition
* **MIDI Toolbox**: Eerola, T., & Toiviainen, P. (2004). MIDI Toolbox: MATLAB Tools for Music Research
* **MUST**: Clemente, A., Vila-Vidal, M., Pearce, M. T., et al. (2020). A Set of 200 Musical Stimuli Varying in Balance, Contour, Symmetry, and Complexity
* **Melsim**: Silas, S., & Frieler, K. (n.d.). Melsim: Framework for calculating tons of melodic similarities
* **SIMILE**: Müllensiefen, D., & Frieler, K. (2006). The Simile algorithms documentation 0.3
* **Partitura**: Cancino-Chacón, C. (2022). Partitura
* **Novel**: Custom features introduced in this package

Feature types
-------------

* **Descriptor**: Returns a single scalar value (``int``, ``float``, ``bool``)
* **Sequence**: Returns a collection (``list``, ``tuple``, ``dict``, etc.)

Fidelity
--------

The **Fidelity** column says how a feature compares with the toolbox it
reimplements, as checked by the package's reference tests:

* **matches reference**: agrees with the reference implementation's output on
  the reference melodies (within 1% for jSymbolic, MIDI Toolbox and MUST;
  to 7 significant figures for FANTASTIC).
  FANTASTIC features are compared with ``fantastic_parity=True``; by default
  they follow FANTASTIC's published definitions, which fix bugs in its R code
  (see :doc:`usage`).
* **known deviation**: differs on purpose or for a known reason, explained in
  the feature's notes or the usage guide (for example the Narmour features
  average over all three-note groups, where MIDI Toolbox scores the last).
* **unvalidated**: no reference output to compare with.

Programmatic metadata
---------------------

.. code-block:: python

   import melody_features as mf

   metadata = mf.get_feature_metadata()
   names = mf.list_available_features()

``get_feature_metadata()`` also has ``fidelity`` and ``fidelity_reference``,
``sd_convention`` (``"sample"`` or ``"population"`` for each standard
deviation) and ``same_quantity_as`` (another column measuring the same
quantity under another toolbox's definition, with different units,
normalisation or binning).

Full function signatures and docstrings for every feature are also in the API
reference under :doc:`api/feature_definitions/index`.
