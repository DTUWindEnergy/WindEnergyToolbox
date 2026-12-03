import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from wetb.dlb.report_generator.dlb_utils import finish_figure
from wetb.dlb.report_generator.dlb_utils import dlc_colors, ensure_output_dir, normalize_m_values, normalize_sensor_ids
from wetb.dlb.report_generator.dlb_utils import latex_escape, write_text_file
from wetb.dlb.report_generator.dlb_latex import fit_table_latex_to_page
from wetb.dlb.report_generator.sections.base import ReportSection


def component_sensor_title(component, sensor_name):
    """Prefix a sensor name only when it does not already name its component."""
    component_label = " ".join(str(component or "").split())
    sensor_label = " ".join(str(sensor_name).split())
    if not component_label or sensor_label.casefold().startswith(component_label.casefold()):
        return sensor_label
    return f"{component_label} {sensor_label}"


def directional_summary_table(components, case_data):
    """Summarize peak directional loads at each configured sensor and case."""
    rows = []
    for component in components.values():
        enabled = component.enabled_sections
        for case_name, datasets in case_data.items():
            equivalent = datasets.get('dlb_directional_equivalent') if 'directional_equivalent' in enabled else None
            extreme = datasets.get('dlb_directional_extreme') if 'directional_extreme' in enabled else None
            eq_ids = component.sensor_ids.get('dlb_directional_equivalent', []) if equivalent is not None else []
            ext_ids = component.sensor_ids.get('dlb_directional_extreme', []) if extreme is not None else []
            eq_names = {str(equivalent.sensor_name.values[i]): m for i, m in zip(eq_ids, normalize_m_values(component.fatigue_m, eq_ids))} if eq_ids else {}
            ext_names = {str(extreme.sensor_name.values[i]) for i in ext_ids}
            for name in dict.fromkeys([*eq_names, *sorted(ext_names)]):
                row = {'Component': latex_escape(component.label), 'Sensor': latex_escape(name),
                       'Case': latex_escape(case_name), 'Peak DEL': '--', 'DEL angle': '--',
                       'm': '--', 'Peak extreme': '--', 'Extreme angle': '--', 'DLC': '--', 'Unit': '--'}
                units = []
                if name in eq_names and np.isfinite(equivalent.sel(sensor_name=name, m=eq_names[name]).values).any():
                    values = equivalent.sel(sensor_name=name, m=eq_names[name])
                    idx = int(np.nanargmax(np.abs(values.values)))
                    row.update({'Peak DEL': f'{values.values[idx]:.3e}', 'DEL angle': f'{values.angle.values[idx]:g}', 'm': str(eq_names[name])})
                    if 'sensor_unit' in values.coords:
                        units.append(str(values.sensor_unit.item()))
                if name in ext_names and np.isfinite(extreme.sel(sensor_name=name).values).any():
                    values = extreme.sel(sensor_name=name)
                    idx = np.unravel_index(np.nanargmax(np.abs(values.values)), values.shape)
                    peak = values.isel(dict(zip(values.dims, idx)))
                    row.update({'Peak extreme': f'{peak.item():.3e}', 'Extreme angle': f'{peak.angle.item():g}'})
                    if 'dlc' in peak.coords:
                        row['DLC'] = latex_escape(peak.dlc.item())
                    if 'sensor_unit' in values.coords:
                        units.append(str(values.sensor_unit.item()))
                if len(set(units)) > 1:
                    raise ValueError(f'Directional load units do not match for {name}')
                if units:
                    row['Unit'] = latex_escape(units[0])
                rows.append(row)
    if not rows:
        return ''
    dataframe = pd.DataFrame(rows)
    return '\n'.join(fit_table_latex_to_page(dataframe.iloc[start:start + 20].to_latex(
        index=False, escape=False, caption='Peak directional loads' +
        (f' (part {start // 20 + 1})' if len(dataframe) > 20 else '')))
        for start in range(0, len(dataframe), 20))


def plot_load_envl(
    da: xr.DataArray, sensor_input, component=None, sort_sensors=True,
    save_dir=None, show=True,
):
    """Plot DLC directional loads and their shaded maximum envelope."""
    selected = da.isel(sensor_name=sensor_input)
    title = str(np.asarray(selected.sensor_name.values).reshape(-1)[0])
    if 'sensor_name' in selected.dims:
        selected = selected.squeeze('sensor_name', drop=True)
    angle = selected.angle.values
    theta = np.deg2rad(np.append(angle, angle[0]))
    loads = selected.transpose('dlc', 'angle').values
    envelope = np.max(loads, axis=0)
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.fill(theta, np.append(envelope, envelope[0]), color='red', alpha=0.12,
            label='Maximum envelope', zorder=1)
    colors = dlc_colors(len(selected.dlc))
    for index, dlc in enumerate(selected.dlc.values):
        ax.plot(theta, np.append(loads[index], loads[index, 0]), color=colors[index],
                marker='o', alpha=0.6, label=f'DLC {dlc}', zorder=2)
    ax.set_xticks(np.deg2rad(angle + 150))
    ax.set_title(component_sensor_title(component, title))
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, -0.1),
              ncol=min(4, len(handles)), fontsize=10)
    fig.tight_layout()
    save_path = None
    if save_dir is not None:
        save_dir = ensure_output_dir(save_dir)
        save_path = save_dir / f"{title.replace(' ', '_').replace(':', '')}.png"
    finish_figure(fig, save_path=save_path, show=show)


def plot_load_envl_cases(
    cases, sensor_input, component=None, sort_sensors=True, save_dir=None, show=True,
):
    """Overlay DLC loads and shaded maximum envelopes for both cases."""
    if not cases:
        return
    sensors = normalize_sensor_ids(sensor_input, sort_sensors)
    save_dir = ensure_output_dir(save_dir)
    reference = next(iter(cases.values()))
    dlcs = sorted({str(dlc) for data in cases.values() for dlc in data.dlc.values})
    color_by_dlc = dict(zip(dlcs, dlc_colors(len(dlcs))))
    for sensor_id in sensors:
        ref_sensor = reference.isel(sensor_name=sensor_id)
        title = component_sensor_title(component, str(ref_sensor.sensor_name.item()))
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
        for case_idx, (case_name, data) in enumerate(cases.items()):
            sensor = data.isel(sensor_name=sensor_id).transpose('dlc', 'angle')
            angle = sensor.angle.values
            theta = np.deg2rad(np.append(angle, angle[0]))
            loads = sensor.values
            envelope = np.max(loads, axis=0)
            if case_idx == 0:
                ax.fill(theta, np.append(envelope, envelope[0]), color='red', alpha=0.12, zorder=1)
            else:
                ax.fill(theta, np.append(envelope, envelope[0]), facecolor='none',
                        edgecolor=(0.7, 0, 0, 0.3), hatch='///', linewidth=1, zorder=1)
            for index, dlc in enumerate(sensor.dlc.values):
                color = color_by_dlc[str(dlc)]
                ax.plot(theta, np.append(loads[index], loads[index, 0]), color=color,
                        linestyle='-' if case_idx == 0 else '--',
                        alpha=0.6 if case_idx == 0 else 1, zorder=2)
                ax.plot(np.deg2rad(angle), loads[index],
                        color=color, linestyle='', marker='o' if case_idx == 0 else 's',
                        markersize=6 if case_idx == 0 else 8,
                        markerfacecolor=color if case_idx == 0 else 'none',
                        alpha=0.6 if case_idx == 0 else 1, zorder=2)
        ax.set_xticks(np.deg2rad(ref_sensor.angle.values + 150))
        ax.set_title(f'{title} directional extreme comparison')
        handles = [Line2D([], [], color=color_by_dlc[dlc], label=f'DLC {dlc}') for dlc in dlcs]
        for index, case_name in enumerate(cases):
            handles.append(Line2D([], [], color='black', marker='o' if index == 0 else 's',
                                  markersize=6 if index == 0 else 8,
                                  linestyle='-' if index == 0 else '--',
                                  markerfacecolor='black' if index == 0 else 'none',
                                  alpha=0.6 if index == 0 else 1, label=str(case_name)))
            handles.append(Patch(facecolor=(1, 0, 0, 0.12) if index == 0 else 'none',
                                 edgecolor=(0.7, 0, 0, 0.3),
                                 hatch=None if index == 0 else '///',
                                 label=f'{case_name} maximum'))
        ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.1),
                  ncol=min(4, len(handles)), fontsize=9)
        fig.tight_layout()
        save_path = None
        if save_dir is not None:
            name = title.replace(' ', '_').replace(':', '').replace('/', '_')
            save_path = save_dir / f'{name}_directional_extreme_comparison.png'
        finish_figure(fig, save_path=save_path, show=show)

def plot_dir_load_envl(
    da: xr.DataArray,
    sensor_input,
    m_value,
    component=None,
    sort_sensors: bool = True,
    save_dir: str | None = None,
    show: bool = True,
):
    """Plot directional equivalent-load envelopes for selected sensors.

    Parameters
    ----------
    da : xarray.DataArray
        Directional equivalent-load data.
    sensor_input : iterable of int
        Sensor indexes to plot.
    m_value : scalar or iterable
        Fatigue exponents aligned with the selected sensors.
    """

    sensors = normalize_sensor_ids(sensor_input, sort_sensors)
    m_values = normalize_m_values(m_value, sensors)

    # Keep axes two-dimensional even for one sensor so the common iteration
    # below does not require a special one-sensor branch.
    fig, axes = plt.subplots(
        1,
        len(sensors),
        figsize=(5 * len(sensors), 6),
        subplot_kw=dict(polar=True),
        squeeze=False,
    )

    subplot_titles = []

    for ax, sensor_id, m_val in zip(axes.ravel(), sensors, m_values):
        da_sensor = da.isel(sensor_name=[sensor_id]).sel(m=m_val)
        angle = da_sensor.angle.values
        load_design = da_sensor.values

        plot_angle = np.append(angle, angle[0])
        plot_ld = np.append(load_design[0, :], load_design[0, 0])
        plot_title = str(da_sensor.sensor_name.values[0])

        ax.plot(np.deg2rad(plot_angle), plot_ld, "-o")
        ax.set_xticks(np.deg2rad(angle + 150))
        ax.set_title(plot_title, fontsize=10)
        subplot_titles.append(plot_title)

    plt.tight_layout()

    save_path = None
    if save_dir is not None:
        save_dir = ensure_output_dir(save_dir)
        if component is None:
            safe_title = "_to_".join(str(title).replace(" ", "_").replace(":", "").replace("/", "_") for title in subplot_titles)
        else:
            safe_title = f"{str(component).replace(' ', '_').replace(':', '').replace('/', '_')}_directional_equivalent_loads"
        fname = f"{safe_title}.png"
        save_path = save_dir / fname

    finish_figure(fig, save_path=save_path, show=show)


def plot_dir_load_envl_cases(
    cases,
    sensor_input,
    m_value,
    component=None,
    sort_sensors: bool = True,
    save_dir: str | None = None,
    show: bool = True,
):
    """Overlay directional equivalent load envelopes for one sensor across cases."""
    if not cases:
        return

    sensors = normalize_sensor_ids(sensor_input, sort_sensors)
    m_values = normalize_m_values(m_value, sensors)
    save_dir = ensure_output_dir(save_dir)

    reference = next(iter(cases.values()))

    for local_idx, sensor_id in enumerate(sensors):
        m_val = m_values[local_idx]
        ref_sensor = reference.isel(sensor_name=[sensor_id]).sel(m=m_val)
        angle = ref_sensor.angle.values
        plot_angle = np.append(angle, angle[0])
        plot_title = str(ref_sensor.sensor_name.values[0])

        fig, ax = plt.subplots(figsize=(10, 6), subplot_kw=dict(polar=True))

        case_line_styles = ("-", "--", ":", "-.")
        case_markers = ("o", "s", "^", "D")
        for case_idx, (case_name, da_case) in enumerate(cases.items()):
            da_sensor = da_case.isel(sensor_name=[sensor_id]).sel(m=m_val)
            load_design = da_sensor.values
            plot_ld = np.append(load_design[0, :], load_design[0, 0])
            if case_idx == 0:
                ax.fill(np.deg2rad(plot_angle), plot_ld, color='red', alpha=0.12, zorder=1)
            else:
                ax.fill(np.deg2rad(plot_angle), plot_ld, facecolor='none',
                        edgecolor=(0.7, 0, 0, 0.3), hatch='///', linewidth=1, zorder=1)
            ax.plot(
                np.deg2rad(plot_angle),
                plot_ld,
                linestyle=case_line_styles[case_idx % len(case_line_styles)],
                color = 'red',
                marker=case_markers[case_idx % len(case_markers)],
                markersize=6 if case_idx == 0 else 8,
                markerfacecolor='red' if case_idx == 0 else 'none',
                markeredgecolor='red',
                alpha=0.6 if case_idx == 0 else 1,
                zorder=2,
                label=str(case_name),
            )

        ax.set_xticks(np.deg2rad(angle + 150))
        ax.legend(loc="best")

        title = component_sensor_title(component, plot_title)

        fig.suptitle(f"{title} directional equivalent comparison")
        plt.tight_layout()

        save_path = None
        if save_dir is not None:
            safe_title = title.replace(" ", "_").replace(":", "").replace("/", "_")
            fname = f"{safe_title}_directional_equivalent_comparison.png"
            save_path = save_dir / fname

        finish_figure(fig, save_path=save_path, show=show)



class DirectionalExtremeSection(ReportSection):
    """Generate directional extreme-load figures for report components."""
    key = "directional_extreme"
    dataset_key = "dlb_directional_extreme"
    psf_dataset_key = "dlb_directional_extreme_psf"
    dataset_keys = (dataset_key, psf_dataset_key)
    latex_title = "Directional Extreme Loads"
    latex_figure_subdirectory = "figures/directional_extreme"

    def is_available(self):
        """Return whether precomputed directional extreme loads are available."""
        return self.dataset_key in self.report.case_data[self.report.reference_case]

    def generate(self, component_name, component):
        """Generate directional extreme figures for one component."""
        sensor_ids = component.sensor_ids.get(self.dataset_key, [])
        if not sensor_ids:
            return
        component_path = self.component_path(component_name)
        base_path = self.report.output_dir / component_path
        datasets = {name: data[self.dataset_key]
                    for name, data in self.report.case_data.items()}
        if len(datasets) == 2:
            # Comparison figures overlay matching sensor/DLC data only after
            # report-level validation has confirmed aligned coordinates.
            comparison_dir = base_path / "figures" / "directional_extreme" / "comparison"
            comparison_dir.mkdir(parents=True, exist_ok=True)
            self.clear_matching_files(comparison_dir, "*.png")
            for sensor_id in sensor_ids:
                plot_load_envl_cases(datasets, sensor_input=[sensor_id], component=component_name,
                                     save_dir=str(comparison_dir), show=False)
            return

        for sensor_id in sensor_ids:
            plot_load_envl(
                self.report.case_data[self.report.reference_case][self.dataset_key], sensor_input=[sensor_id],
                component=component_name,
                save_dir=str(base_path / "figures" / "directional_extreme"), show=False,
            )


class DirectionalEquivalentSection(ReportSection):
    """Generate directional equivalent-load tables and figures."""
    key = "directional_equivalent"
    dataset_key = "dlb_directional_equivalent"
    dataset_keys = (dataset_key,)
    latex_title = "Directional Equivalent Loads"
    latex_figure_subdirectory = "figures/directional_equivalent"

    @staticmethod
    def directional_loads_table(datasets, sensor_ids, m_values, component_name, extreme_datasets=None):
        """Render the plotted precomputed values, retaining each case and angle."""
        rows = []
        for sensor_id, m_value in zip(sensor_ids, m_values):
            for case_name, data in datasets.items():
                selected = data.isel(sensor_name=sensor_id).sel(m=m_value)
                unit = selected.coords.get('sensor_unit')
                for angle, value in zip(selected.angle.values, selected.values):
                    extreme_value = None
                    extreme = (extreme_datasets or {}).get(case_name)
                    if extreme is not None and selected.sensor_name.item() in extreme.sensor_name.values and angle in extreme.angle.values:
                        point = extreme.sel(sensor_name=selected.sensor_name.item(), angle=angle)
                        if unit is not None and 'sensor_unit' in point.coords and unit.item() != point.sensor_unit.item():
                            raise ValueError('Directional equivalent and extreme load units do not match')
                        extreme_value = point.max('dlc').item() if 'dlc' in point.dims else point.item()
                    rows.append({
                        'Sensor': latex_escape(selected.sensor_name.item()),
                        'Case': latex_escape(case_name),
                        'm': m_value,
                        'Angle (deg)': angle,
                        'Equivalent load': value,
                        'Extreme load': extreme_value,
                        'Unit': latex_escape(unit.item()) if unit is not None else '',
                    })
        dataframe = pd.DataFrame(rows)
        tables = []
        for start in range(0, len(dataframe), 20):
            caption = f'Directional lifetime DEL and factored extreme envelope for {latex_escape(component_name)}'
            if len(dataframe) > 20:
                caption += f' (part {start // 20 + 1})'
            tables.append(fit_table_latex_to_page(dataframe.iloc[start:start + 20].to_latex(
                index=False, escape=False, float_format='%.3e', na_rep='--', caption=caption,
            )))
        return '\n'.join(tables)

    def is_available(self):
        """Return whether precomputed directional equivalent loads are available."""
        return self.dataset_key in self.report.case_data[self.report.reference_case]

    def generate(self, component_name, component):
        """Generate directional equivalent-load figures for one component."""
        sensor_ids = component.sensor_ids.get(self.dataset_key, [])
        if not sensor_ids:
            return
        component_path = self.component_path(component_name)
        base_path = self.report.output_dir / component_path
        m_values = normalize_m_values(component.fatigue_m, sensor_ids)
        figure_dir = base_path / "figures" / "directional_equivalent"
        figure_dir.mkdir(parents=True, exist_ok=True)
        datasets = {name: data[self.dataset_key]
                    for name, data in self.report.case_data.items()}
        extremes = {name: data.get('dlb_directional_extreme')
                    for name, data in self.report.case_data.items()} if 'directional_extreme' in component.enabled_sections else {}
        table = self.directional_loads_table(datasets, sensor_ids, m_values, component_name, extremes)
        write_text_file(base_path / 'latex_tables' / 'directional_equivalent' / 'directional_equivalent.tex', table)

        if len(datasets) == 2:
            # Equivalent loads need the per-sensor fatigue exponent supplied
            # alongside the sensor index for each comparison figure.
            comparison_dir = figure_dir / "comparison"
            comparison_dir.mkdir(parents=True, exist_ok=True)
            self.clear_matching_files(comparison_dir, "*.png")
            for local_idx, sensor_id in enumerate(sensor_ids):
                plot_dir_load_envl_cases(
                    datasets, sensor_input=[sensor_id], m_value=[m_values[local_idx]],
                    component=component_name, save_dir=str(comparison_dir), show=False,
                )
            return

        self.clear_matching_files(figure_dir, "*.png")
        plot_dir_load_envl(
            self.report.case_data[self.report.reference_case][self.dataset_key], sensor_input=sensor_ids,
            m_value=m_values, component=component_name, save_dir=str(figure_dir), show=False,
        )
