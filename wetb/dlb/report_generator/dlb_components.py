from wetb.dlb.report_generator.dlb_utils import get_component_ids

class Component:
    """Configure one named group of sensors in a generated report.

    A component defines which report sections to create, how to locate its
    sensors in every input dataset, and the Wöhlner exponent to use for its
    fatigue outputs.  The report resolves the configured ``match`` rule for
    each loaded dataset before it generates tables and figures.

    Parameters
    ----------
    name : str
        Unique component identifier. It is used in output paths and, unless
        ``label`` is supplied, as the display name.
    sections : {"all", str, iterable of str}
        Sections requested for the component. ``"all"`` expands to every
        section supported by :class:`DLBReport`; duplicate explicit names are
        removed while preserving their supplied order.
    fatigue_m : number or iterable of numbers
        Wohler exponent used by equivalent-load and fatigue outputs.
    match : str or dict
        SensorSearch arguments. A string is shorthand for ``{"name": match}``.
        Dictionary keys are name, unit, desc, htc, label, and id.
    label : str, optional
        Display name for tables and report headings. Defaults to ``name``.

    Attributes
    ----------
    name : str
        Component identifier.
    label : str
        Display name.
    enabled_sections : list of str
        Normalized requested section names.
    fatigue_m : number or iterable of numbers
        Configured Wohler exponent or exponents.
    match : dict
        SensorSearch keyword arguments.
    sensor_ids : dict[str, list[int]]
        Sensor indexes resolved per dataset. This is populated by
        :meth:`resolve_sensor_ids` when the report is generated.

    Notes
    -----
    Text matching ignores case and spaces and uses substring matching. Different
    fields use AND; multiple terms within one field use OR.
    """

    def __init__(self, name, sections, fatigue_m, match, label=None):
        if fatigue_m is None:
            raise ValueError("Component fatigue_m must be defined.")
        if match is None:
            raise ValueError("Component match must be defined.")
        self.name = str(name)
        self.label = str(label or name)
        self.enabled_sections = self._normalize_sections(sections)
        self.fatigue_m = fatigue_m
        self.match = self._normalize_match(match)
        # Dataset keys map to sensor indexes because datasets can have different
        # sensor orderings or omit sensors entirely.
        self.sensor_ids = {}

    @staticmethod
    def _normalize_sections(section_names):
        """Return unique requested section names.

        Parameters
        ----------
        section_names : str or iterable of str
            Requested report sections, or ``"all"``.

        Returns
        -------
        list of str
            Requested section names in their supplied order.
        """
        if section_names is None:
            raise ValueError("Component sections must be defined.")
        if section_names == "all":
            return ["all"]
        if isinstance(section_names, str):
            section_names = [section_names]
        sections = []
        for section_name in section_names:
            if section_name not in sections:
                sections.append(section_name)
        return sections

    @staticmethod
    def _normalize_match(match):
        """Convert a component sensor matcher to its canonical mapping.

        Parameters
        ----------
        match : str or dict
            SensorSearch keyword arguments, or a sensor-name string.

        Returns
        -------
        dict
            Mapping containing supported match criteria.
        """
        if isinstance(match, str):
            return {"name": match}
        elif isinstance(match, dict):
            supported = {"name", "unit", "desc", "htc", "label", "id"}
            if not match or set(match) - supported:
                raise ValueError(f"Component match must use SensorSearch fields: {sorted(supported)}")
            return dict(match)
        raise ValueError("Component match must be either a string or a dict.")

    def get_sensor_ids(self, dataset, dataset_key):
        """Select raw sensors by match and generated load rows by component name."""
        if dataset_key in {'extreme', 'dlb_extreme', 'directional_extreme',
                           'directional_equivalent', 'dlb_directional_extreme',
                           'dlb_directional_equivalent'}:
            if 'sensor_name' not in dataset.coords:
                return []
            names = {self.name.casefold()}
            if 'directional' in dataset_key:
                names = {f'{self.name} force'.casefold(), f'{self.name} moment'.casefold()}
            return [i for i, name in enumerate(dataset['sensor_name'].values)
                    if str(name).casefold() in names]
        return get_component_ids(self.match, dataset)

    def resolve_sensor_ids(self, datasets, dataset_keys):
        """Resolve and store component sensor indexes for each available dataset.

        Parameters
        ----------
        datasets : dict
            Loaded datasets keyed by report dataset name.
        dataset_keys : iterable of str
            Dataset names for which indexes should be stored.
        """
        self.sensor_ids = {}
        for dataset_key in dataset_keys:
            if dataset_key not in datasets:
                self.sensor_ids[dataset_key] = []
                continue

            dataset = datasets[dataset_key]
            self.sensor_ids[dataset_key] = self.get_sensor_ids(dataset, dataset_key)


