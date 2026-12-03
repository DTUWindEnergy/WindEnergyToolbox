import numpy as np
import re
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from wetb.dlb.report_generator.dlb_latex import (
    fit_table_latex_to_page,
    include_png_files_by_folder,
)
from wetb.dlb.report_generator.dlb_utils import finish_figure, finish_subplot_grid, make_subplot_grid
from wetb.dlb.report_generator.sections.base import ReportSection
from wetb.dlb.report_generator.dlb_utils import (
    ensure_output_dir,
    latex_escape,
    latex_filename,
    dlc_colors,
    group_load_sensors,
    normalize_sensor_ids,
    write_text_file,
)


def plot_operating_responses(case_data, output_dir):
    """Generate available operating responses from per-run statistics."""
    output_dir = ensure_output_dir(output_dir)
    for path in output_dir.glob('*_all_DLCs.png'):
        path.unlink()
    if not all('statistics' in data for data in case_data.values()):
        return

    responses = {}
    for case_name, datasets in case_data.items():
        data = datasets['statistics']
        if not {'sensor_name', 'sensor_description', 'statistic', 'wsp', 'dlc'} <= set(data.coords):
            print(f"WARNING: Skipping overview plots for '{case_name}': statistics metadata is incomplete.")
            return
        if not {'min', 'mean', 'max'} <= set(data.statistic.values):
            print(f"WARNING: Skipping overview plots for '{case_name}': min/mean/max statistics are required.")
            return
        names = [str(name).strip() for name in data.sensor_name.values]
        descriptions = [str(desc).strip().lower() for desc in data.sensor_description.values]
        def find(pattern):
            return next((i for i, name in enumerate(names) if re.fullmatch(pattern, name, re.I)), None)
        power = find(r'DLL\s+inp\s*2\s*:\s*2')
        rotor = next((i for i, (name, desc) in enumerate(zip(names, descriptions))
                      if name == 'Omega' or desc == 'rotor speed'), None)
        pitch = [find(rf'DLL\s+inp\s*4\s*:\s*{blade}') for blade in (1, 2, 3)]
        signals = {}
        if power is not None:
            signals['Generator power'] = (data.isel(sensor_name=power, drop=True) / 1e6, 'MW')
        if rotor is not None:
            signals['Rotor speed'] = (data.isel(sensor_name=rotor, drop=True), 'rad/s')
        if all(index is not None for index in pitch):
            signals['Collective blade pitch'] = (
                data.isel(sensor_name=pitch).mean('sensor_name') * (180 / np.pi), 'deg')
        responses[case_name] = signals

    names = [name for name in ('Generator power', 'Rotor speed', 'Collective blade pitch')
             if all(name in signals for signals in responses.values())]
    if not names:
        print('WARNING: No operating response channels are available in all cases.')
        return
    for name in set(('Generator power', 'Rotor speed', 'Collective blade pitch')) - set(names):
        print(f"WARNING: Skipping overview plot '{name}': required sensors are unavailable.")
    dlcs = sorted({str(dlc) for datasets in case_data.values()
                   for dlc in datasets['statistics'].dlc.values})
    colors = dlc_colors(len(dlcs))
    speeds = np.unique(np.concatenate([datasets['statistics'].wsp.values for datasets in case_data.values()]))
    offset = np.min(np.diff(speeds)) * 0.08 if len(speeds) > 1 else 0.2
    fig, axes = plt.subplots(len(names), 1, figsize=(8, 3.3 * len(names)), squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        for dlc_idx, dlc in enumerate(dlcs):
            color = colors[dlc_idx]
            for case_idx, (case_name, signals) in enumerate(responses.items()):
                data = signals[name][0]
                values = data.where(data.dlc.astype(str) == dlc, drop=True)
                if not values.filename.size:
                    continue
                shift = 0 if len(responses) == 1 else (-offset if case_idx == 0 else offset)
                for statistic, marker in (('min', 'v'), ('mean', 's'), ('max', '^')):
                    ax.plot(values.wsp.values + shift, values.sel(statistic=statistic).values,
                            linestyle='', marker=marker, color=color, markeredgecolor=color,
                            markerfacecolor=color if case_idx == 0 else 'none',
                            alpha=0.6 if case_idx == 0 else 1)
        unit = next(iter(responses.values()))[name][1]
        ax.set(xlabel='Wind Speed [m/s]', ylabel=f'{name} [{unit}]', title=name)
        ax.grid(True)
    handles = [Line2D([], [], linestyle='', marker='o', color=colors[i], alpha=0.6,
                      label=f'DLC {dlc}') for i, dlc in enumerate(dlcs)]
    handles += [Line2D([], [], linestyle='', marker=marker, color='black', alpha=0.6,
                       label=statistic.title())
                for statistic, marker in (('min', 'v'), ('mean', 's'), ('max', '^'))]
    if len(responses) > 1:
        handles += [Line2D([], [], linestyle='', marker='o', color='black',
                           markerfacecolor='black' if i == 0 else 'none',
                           alpha=0.6 if i == 0 else 1, label=case_name)
                    for i, case_name in enumerate(responses)]
    fig.legend(handles=handles, loc='lower center', ncol=min(4, len(handles)), fontsize=9)
    fig.tight_layout(rect=(0, min(0.25, 0.04 + 0.025 * ((len(handles) + 3) // 4)), 1, 1))
    fig.savefig(output_dir / 'operating_responses_all_DLCs.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_dlc_statistics(da: xr.DataArray, sensor_input, sensor_title=None,
                        sort_sensors=True, save_dir=None, show=True, plots_per_file=6, _ax=None):
    """Plot all DLCs together for each selected sensor."""
    sensors = normalize_sensor_ids(sensor_input, sort_sensors)
    da_sel = da.isel(sensor_name=sensors)
    if sensor_title is None:
        sensor_title = [str(da_sel.sensor_name.values[i]) for i in range(len(sensors))]
    for sensor in range(len(sensors)):
        da_sensor = da_sel.isel(sensor_name=sensor)
        if _ax is None:
            fig, axes = make_subplot_grid(n_panels=1)
            ax = axes[0]
        else:
            ax = _ax
        dlcs = np.unique(da_sensor.dlc.values)
        colors = dlc_colors(len(dlcs))
        dlc_handles = []
        for i, dlc in enumerate(dlcs):
            values = da_sensor.where(da_sensor.dlc == dlc, drop=True)
            color = colors[i]
            dlc_handles.append(Line2D([], [], linestyle="", marker="o", color=color,
                                      alpha=0.6, label=f"DLC {dlc}"))
            for statistic, marker in (("min", "v"), ("mean", "s"), ("max", "^")):
                ax.plot(values.wsp.values, values.sel(statistic=statistic).values,
                        linestyle="", marker=marker, alpha=0.6, color=color)
        for statistic, marker in (("min", "v"), ("mean", "s"), ("max", "^")):
            ax.plot([], [], linestyle="", marker=marker, alpha=0.6, color="black", label=statistic.title())
        ax.set(xlabel="Wind Speed [m/s]", ylabel=da_sensor.sensor_unit.values,
               title=f"{sensor_title[sensor]} {da_sensor.sensor_name.values}")
        handles = dlc_handles + ax.get_legend_handles_labels()[0]
        ax.legend(handles=handles, fontsize=10, loc='upper center',
                  bbox_to_anchor=(0.5, -0.16), ncol=min(4, len(handles)))
        ax.grid(True)
        output_dir = ensure_output_dir(save_dir)
        save_path = None
        if output_dir is not None:
            name = str(da_sensor.sensor_name.values).replace(" ", "_").replace(":", "").replace("/", "_")
            save_path = output_dir / f"{sensor_title[sensor]}_{name}_all_DLCs.png"
        if _ax is None:
            finish_subplot_grid(fig, axes, 1, save_path=save_path, show=show)


def plot_dlc_statistics_cases(case_data, sensor_input, sensor_title=None,
                              sort_sensors=True, save_dir=None, show=True, plots_per_file=6, _ax=None):
    """Plot statistics for all DLCs and comparison cases on one axis."""
    case_names = list(case_data)
    first_da = case_data[case_names[0]]
    # Comparison-case validation guarantees that this reference supplies
    # compatible sensor labels and units for all cases.
    sensors = normalize_sensor_ids(sensor_input, sort_sensors)
    if sensor_title is None:
        sensor_title = [str(first_da.sensor_name.values[i]) for i in sensors]
    all_dlcs = sorted({str(dlc) for da in case_data.values()
                       for dlc in np.unique(da.isel(sensor_name=sensors).dlc.values)})
    colors = dlc_colors(len(all_dlcs))
    speeds = np.unique(np.concatenate([da.wsp.values for da in case_data.values()]))
    offset = np.min(np.diff(speeds)) * 0.08 if len(speeds) > 1 else 0.2
    for sensor_idx, sensor_id in enumerate(sensors):
        if _ax is None:
            fig, axes = make_subplot_grid(n_panels=1)
            ax = axes[0]
        else:
            ax = _ax
        for dlc_idx, dlc in enumerate(all_dlcs):
            color = colors[dlc_idx]
            for case_idx, (case_name, da) in enumerate(case_data.items()):
                values = da.isel(sensor_name=sensor_id).where(da.dlc.astype(str) == dlc, drop=True)
                if not values.filename.size:
                    continue
                for statistic, marker in (("min", "v"), ("mean", "s"), ("max", "^")):
                    ax.plot(values.wsp.values + (-offset if case_idx == 0 else offset),
                            values.sel(statistic=statistic).values, linestyle="", marker=marker,
                            color=color, markerfacecolor=color if case_idx == 0 else "none",
                            markeredgecolor=color,
                            alpha=0.6 if case_idx == 0 else 1)
        handles = [Line2D([], [], linestyle="", marker="o", color=colors[i],
                          alpha=0.6, label=f"DLC {dlc}") for i, dlc in enumerate(all_dlcs)]
        handles += [Line2D([], [], linestyle="", marker=marker, color="black", alpha=0.6,
                           label=statistic.title())
                    for statistic, marker in (("min", "v"), ("mean", "s"), ("max", "^"))]
        handles += [Line2D([], [], linestyle="", marker="o", color="black",
                           markerfacecolor="black" if i == 0 else "none",
                           markeredgecolor="black",
                           alpha=0.6 if i == 0 else 1, label=case_name)
                    for i, case_name in enumerate(case_names)]
        reference = first_da.isel(sensor_name=sensor_id)
        ax.set(xlabel="Wind Speed [m/s]", ylabel=reference.sensor_unit.values,
               title=f"{sensor_title[sensor_idx]} {reference.sensor_name.values}")
        ax.legend(handles=handles, fontsize=10, loc='upper center',
                  bbox_to_anchor=(0.5, -0.16), ncol=min(4, len(handles)))
        ax.grid(True)
        output_dir = ensure_output_dir(save_dir)
        save_path = None
        if output_dir is not None:
            name = str(reference.sensor_name.values).replace(" ", "_").replace(":", "").replace("/", "_")
            save_path = output_dir / f"{sensor_title[sensor_idx]}_{name}_all_DLCs.png"
        if _ax is None:
            finish_subplot_grid(fig, axes, 1, save_path=save_path, show=show)


class StatisticsSection(ReportSection):
    """Generate DLC statistics tables and figures for report components."""
    key = "statistics"
    dataset_key = "statistics"
    dataset_keys = (dataset_key,)
    latex_title = "Statistics"
    latex_table_subdirectory = None
    latex_figure_subdirectory = "figures/stats"

    def render_latex_figures(self, figure_folder, relative_to=None):
        """Group statistics figures by their source folder in LaTeX."""
        return include_png_files_by_folder(figure_folder, relative_to)

    def is_available(self):
        """Return whether statistics input data is available."""
        return self.dataset_key in self.report.case_data[self.report.reference_case]

    @staticmethod
    def dlc_statistics_to_latex(
        da, sensor_input, caption="DLC statistics summary", label="tab:dlc_stats",
        float_format="%.3e", output_path=None,
    ):
        """Render governing max/min statistics for selected sensors as LaTeX."""
        rows = []
        values = da.isel(sensor_name=sensor_input).to_dataframe("value").reset_index()
        for (dlc, sensor_name), group in values.groupby(["dlc", "sensor_name"], sort=True):
            maximum = group[group.statistic == "max"]
            minimum = group[group.statistic == "min"]
            if maximum.empty or minimum.empty:
                continue
            max_idx, min_idx = maximum.value.idxmax(), minimum.value.idxmin()
            # The governing values and their source filenames must come from
            # the same rows, hence index the grouped frame rather than its
            # independently reduced numeric arrays.
            rows.append({
                "DLC": dlc, "Sensor": latex_escape(sensor_name),
                "Unit": latex_escape(maximum.loc[max_idx, "sensor_unit"])
                        if "sensor_unit" in maximum.columns else "",
                "max of max": maximum.loc[max_idx, "value"],
                "min of min": minimum.loc[min_idx, "value"],
                "file of max": latex_filename(maximum.loc[max_idx, "filename"]),
                "file of min": latex_filename(minimum.loc[min_idx, "filename"]),
            })
        latex = fit_table_latex_to_page(pd.DataFrame(rows).to_latex(
            index=False, float_format=float_format, caption=caption, label=label,
            escape=False, longtable=False, column_format="l" * 7,
        ))
        if output_path is not None:
            write_text_file(output_path, latex)
        return latex

    @classmethod
    def dlc_statistics_tables_to_latex_file(
        cls, da, sensor_input, caption_prefix="DLC statistics summary",
        label_prefix="tab:dlc_stats", float_format="%.3e", output_path=None,
    ):
        """Render one statistics table for every selected sensor."""
        tables = []
        for sensor_id in sensor_input:
            name = str(da.sensor_name.values[sensor_id])
            slug = name.replace(" ", "_").replace(":", "").replace("/", "_")
            tables.append(cls.dlc_statistics_to_latex(
                da, [sensor_id], f"{caption_prefix} {name}",
                f"{label_prefix}_{slug}", float_format,
            ))
        latex = "\n\n".join(tables)
        if output_path is not None:
            write_text_file(output_path, latex)
        return latex

    def generate(self, component_name, component):
        """Generate statistics tables and figures for one component."""
        sensor_ids = component.sensor_ids.get(self.dataset_key, [])
        if not sensor_ids:
            return

        component_path = self.component_path(component_name)
        base_path = self.report.output_dir / component_path
        cases = self.report.case_data

        for case_name, case_data in cases.items():
            case_path = self.component_path(case_name)
            table_folder = base_path / "latex_tables" / "stats"
            if len(cases) > 1:
                # Preserve each case's table as a separate input artifact;
                # comparison is represented by the generated plot instead.
                table_folder /= case_path
            self.clear_matching_files(table_folder, "*.tex")
            self.dlc_statistics_tables_to_latex_file(
                case_data[self.dataset_key], sensor_input=sensor_ids,
                caption_prefix=f"Statistics loads per DLC for {component_name} ({case_name})",
                label_prefix=f"tab:statistics_loads_{component_path}_{case_path}",
                output_path=str(table_folder / f"{component_path}.tex"),
            )

        reference_data = self.report.case_data[self.report.reference_case]
        data = reference_data[self.dataset_key]
        stats_dir = base_path / 'figures' / 'stats'
        for sensor_id in sensor_ids:
            name = str(data.sensor_name.values[sensor_id])
            slug = name.strip().lower().replace(' ', '_').replace(':', '')
            self.clear_matching_files(stats_dir / f'{component_path}_{slug}', '*.png')
            self.clear_matching_files(stats_dir / 'comparison' / f'{component_path}_{slug}', '*.png')
        figure_dir = stats_dir / 'grouped'
        self.clear_matching_files(figure_dir, '*.png')
        figure_dir.mkdir(parents=True, exist_ok=True)
        for group_index, group in enumerate(group_load_sensors(data, sensor_ids), 1):
            fig, axes = plt.subplots(len(group), 1, figsize=(8, 3.3 * len(group)), squeeze=False)
            handles = labels = None
            for ax, (_, sensor_id) in zip(axes.ravel(), group):
                if len(cases) == 1:
                    plot_dlc_statistics(data, [sensor_id], sensor_title=[component_path], _ax=ax)
                else:
                    plot_dlc_statistics_cases(
                        {case_name: case_data[self.dataset_key] for case_name, case_data in cases.items()},
                        [sensor_id], sensor_title=[component_path], _ax=ax)
                legend = ax.get_legend()
                if legend is not None:
                    if handles is None:
                        handles = legend.legend_handles
                        labels = [text.get_text() for text in legend.get_texts()]
                    legend.remove()
            if handles:
                fig.legend(handles, labels, loc='lower center', ncol=min(4, len(handles)), fontsize=9)
            fig.tight_layout(rect=(0, min(0.25, 0.04 + 0.025 * ((len(handles or []) + 3) // 4)), 1, 1))
            finish_figure(fig, save_path=figure_dir / f'{component_path}_statistics_{group_index}.png',
                          show=False, close_all=True)