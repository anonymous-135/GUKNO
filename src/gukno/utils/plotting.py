import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from gukno.utils.error_metrics import fourier_nmse, h1_nmse, nmse


FIELD_CMAP = "twilight"
ERROR_CMAP = "magma"
TARGET_COLOR = "black"
PREDICTION_COLOR = "#D55E00"
ERROR_LINE_COLOR = "#0072B2"
ERROR_METRIC_COLORS = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#000000",
)


def plot_error_metrics(t, results):
    positive_values = []
    for metrics in results.values():
        for values in metrics.values():
            values = jnp.ravel(jnp.asarray(values))
            values = values[jnp.isfinite(values) & (values > 0.0)]
            if values.size:
                positive_values.append(values)
    ylim = None
    if positive_values:
        values = jnp.concatenate(positive_values)
        ymin = float(jnp.nanmin(values))
        ymax = float(jnp.nanmax(values))
        ylim = (ymin / 1.2, ymax * 1.2)

    fig, axes = plt.subplots(
        1,
        len(results),
        figsize=(3.25 * max(1, len(results)), 2.5),
        squeeze=False,
    )
    legend_handles = {}
    for ax, (model_name, metrics) in zip(axes[0], results.items(), strict=True):
        for i, (metric, values) in enumerate(metrics.items()):
            (line,) = ax.plot(
                t,
                values,
                label=metric,
                color=ERROR_METRIC_COLORS[i % len(ERROR_METRIC_COLORS)],
            )
            legend_handles.setdefault(metric, line)
        ax.set_title(model_name)
        ax.set_xlabel("t")
    if ylim is not None:
        for ax in axes[0]:
            ax.set_ylim(*ylim)
    for ax in axes[0]:
        ax.set_yscale("log")
    axes[0, 0].set_ylabel("error")
    if legend_handles:
        fig.legend(
            legend_handles.values(),
            legend_handles.keys(),
            loc="lower center",
            ncol=min(len(legend_handles), 5),
            frameon=False,
            fontsize=7,
        )
        fig.subplots_adjust(bottom=0.3, wspace=0.1)
    return fig


def plot_values(values, spec):
    values = jnp.asarray(values)
    if spec.plot_complex_abs or jnp.iscomplexobj(values):
        return jnp.abs(values)
    return values.real


def _downsample_periodic(values, target_size, *, axis):
    """Downsample an aligned periodic grid for error comparison."""
    current_size = values.shape[axis]
    if current_size == target_size:
        return values
    if current_size < target_size or current_size % target_size != 0:
        raise ValueError(
            f"Prediction axis has size {current_size}, which cannot be "
            f"downsampled exactly to target size {target_size}."
        )
    factor = current_size // target_size
    slices = [slice(None)] * values.ndim
    slices[axis] = slice(0, None, factor)
    return values[tuple(slices)]


def _downsample_endpoint_aligned(values, target_size, *, axis):
    """Downsample time points that share an endpoint but exclude the origin."""
    current_size = values.shape[axis]
    if current_size == target_size:
        return values
    if current_size < target_size or current_size % target_size != 0:
        raise ValueError(
            f"Prediction axis has size {current_size}, which cannot be "
            f"downsampled exactly to target size {target_size}."
        )
    factor = current_size // target_size
    slices = [slice(None)] * values.ndim
    slices[axis] = slice(factor - 1, None, factor)
    return values[tuple(slices)]


def _shared_log_error_norm(error_values):
    """Use the best prediction's maximum as a shared logarithmic ceiling."""
    arrays = [jnp.asarray(values) for values in error_values]
    if not arrays:
        return LogNorm(vmin=1e-8, vmax=1.0, clip=True)

    per_prediction_maxima = [
        float(jnp.nanmax(values))
        for values in arrays
    ]
    vmax = min(per_prediction_maxima)
    if not jnp.isfinite(vmax) or vmax <= 0.0:
        return LogNorm(vmin=1e-8, vmax=1.0, clip=True)

    positive_values = [
        values[jnp.isfinite(values) & (values > 0.0)]
        for values in arrays
    ]
    positive_values = [values for values in positive_values if values.size]
    min_positive = min(
        (float(jnp.min(values)) for values in positive_values),
        default=vmax,
    )
    vmin = max(min_positive, vmax * 1e-4)
    if vmin >= vmax:
        vmin = vmax * 0.1
    return LogNorm(vmin=vmin, vmax=vmax, clip=True)


def plot_predictions(
    spec,
    t,
    target,
    predictions,
    *,
    plot_type="auto",
    time_idx=-1,
    channel=0,
    initial_state=None,
    column_titles=None,
):
    if spec.spatial_dims == 1:
        if plot_type in ("auto", "trajectory"):
            return plot_1d_trajectory(
                spec,
                t,
                target,
                predictions,
                channel=channel,
                initial_state=initial_state,
                column_titles=column_titles,
            )
        return plot_1d_final(
            spec,
            target,
            predictions,
            time_idx=time_idx,
            channel=channel,
        )
    if spec.spatial_dims == 2:
        return plot_2d_final(
            spec,
            t,
            target,
            predictions,
            time_idx=time_idx,
            channel=channel,
            initial_state=initial_state,
            column_titles=column_titles,
        )
    raise ValueError(
        f"Plotting is only implemented for 1D and 2D problems, got {spec.spatial_dims}D."
    )


def plot_1d_final(spec, target, predictions, *, time_idx=-1, channel=0):
    target_x = spec.spatial_coordinates(target)[0]
    target_values = plot_values(target[0, time_idx, :, channel], spec)
    pred_values = {
        model_name: plot_values(pred[0, time_idx, :, channel], spec)
        for model_name, pred in predictions.items()
    }
    pred_x = {
        model_name: spec.spatial_coordinates(pred)[0]
        for model_name, pred in predictions.items()
    }
    err_values = {
        model_name: jnp.abs(
            _downsample_periodic(values, target_values.shape[0], axis=0)
            - target_values
        )
        for model_name, values in pred_values.items()
    }
    top_values = jnp.concatenate(
        [jnp.ravel(values) for values in (target_values, *pred_values.values())]
    )
    top_vmin = float(jnp.nanmin(top_values))
    top_vmax = float(jnp.nanmax(top_values))
    error_norm = _shared_log_error_norm(err_values.values())

    ncols = 1 + len(predictions)
    fig, axes = plt.subplots(
        2,
        ncols,
        figsize=(3.25 * ncols, 4.2),
        squeeze=False,
        sharex="col",
        constrained_layout=True,
    )

    axes[0, 0].plot(
        target_x,
        target_values,
        label="Target",
        color=TARGET_COLOR,
    )
    axes[0, 0].set_title("Target")
    axes[0, 0].set_ylim(top_vmin, top_vmax)
    axes[0, 0].set_ylabel(
        spec.channel_names[channel] if channel < len(spec.channel_names) else "u"
    )
    axes[1, 0].axis("off")

    for i, model_name in enumerate(predictions, start=1):
        axes[0, i].plot(
            target_x,
            target_values,
            label="Target",
            color=TARGET_COLOR,
        )
        axes[0, i].plot(
            pred_x[model_name],
            pred_values[model_name],
            label=model_name,
            color=PREDICTION_COLOR,
        )
        axes[1, i].plot(
            target_x,
            jnp.maximum(err_values[model_name], error_norm.vmin),
            label="|err|",
            color=ERROR_LINE_COLOR,
        )
        axes[0, i].set_title(model_name)
        axes[0, i].set_ylim(top_vmin, top_vmax)
        axes[1, i].set_yscale("log")
        axes[1, i].set_ylim(error_norm.vmin, error_norm.vmax)
        axes[1, i].set_xlabel("x")
    if predictions:
        axes[0, 1].legend(frameon=False, fontsize=7)
        axes[1, 1].set_ylabel("|err|")
    return fig


def align_prediction_to_target(prediction, target):
    """Align a fine trajectory to the target's time and spatial grids."""
    prediction = _downsample_endpoint_aligned(
        prediction,
        target.shape[1],
        axis=1,
    )
    for axis in range(2, target.ndim - 1):
        prediction = _downsample_periodic(
            prediction,
            target.shape[axis],
            axis=axis,
        )
    return prediction


def align_1d_prediction_to_target(prediction, target):
    """Backward-compatible 1D alignment wrapper."""
    return align_prediction_to_target(prediction, target)


def trajectory_error_metrics(spec, initial_state, target, prediction):
    dx = spec.dx(initial_state)
    reduce_axes = (0, -1)
    spatial_axes = spec.spatial_axes
    metrics = {
        r"$L^2$": jnp.sqrt(
            nmse(
                prediction,
                target,
                axis=spatial_axes,
                dx=dx,
                periodic=spec.periodic,
            )
        ).mean(reduce_axes),
        r"$H^1$": jnp.sqrt(
            h1_nmse(
                prediction,
                target,
                axis=spatial_axes,
                dx=dx,
                periodic=spec.periodic,
            )
        ).mean(reduce_axes),
        r"$\mathcal{F}^\text{low}$": jnp.sqrt(
            fourier_nmse(
                prediction,
                target,
                axis=spatial_axes,
                dx=dx,
                modes_ratio=[0.0, 0.1],
            )
        ).mean(reduce_axes),
        r"$\mathcal{F}^\text{high}$": jnp.sqrt(
            fourier_nmse(
                prediction,
                target,
                axis=spatial_axes,
                dx=dx,
                modes_ratio=[0.1, 1.0],
            )
        ).mean(reduce_axes),
    }
    for quantity in spec.conserved_quantities:
        axes = quantity.axes or spatial_axes
        predicted_value = quantity.fn(prediction, dx=dx, axes=axes)
        initial_value = quantity.fn(initial_state[:, None], dx=dx, axes=axes)
        numerator = (
            (predicted_value - initial_value).conj()
            * (predicted_value - initial_value)
        ).real
        denominator = (initial_value.conj() * initial_value).real + 1e-12
        metrics[quantity.label] = jnp.sqrt(
            numerator.mean(reduce_axes) / denominator.mean(reduce_axes)
        )
    return metrics


def plot_1d_trajectory(
    spec,
    t,
    target,
    predictions,
    *,
    channel=0,
    initial_state=None,
    column_titles=None,
):
    target_x = spec.spatial_coordinates(target)[0]
    target_t = _downsample_endpoint_aligned(
        jnp.asarray(t),
        target.shape[1],
        axis=0,
    )
    ncols = 1 + len(predictions)
    nrows = 3 if initial_state is not None else 2
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3.25 * ncols, 2.1 * nrows),
        squeeze=False,
        constrained_layout=True,
    )
    target_values = plot_values(target[0, :, :, channel], spec)
    vmin = float(jnp.nanmin(target_values))
    vmax = float(jnp.nanmax(target_values))
    pred_values = {
        model_name: plot_values(pred[0, :, :, channel], spec)
        for model_name, pred in predictions.items()
    }
    err_values = {
        model_name: jnp.abs(
            _downsample_periodic(
                _downsample_endpoint_aligned(
                    values,
                    target_values.shape[0],
                    axis=0,
                ),
                target_values.shape[1],
                axis=1,
            )
            - target_values
        )
        for model_name, values in pred_values.items()
    }
    error_norm = _shared_log_error_norm(err_values.values())
    metric_values = None
    metric_norm = None
    if initial_state is not None:
        metric_values = {
            model_name: trajectory_error_metrics(
                spec,
                initial_state,
                target,
                align_1d_prediction_to_target(
                    predictions[model_name],
                    target,
                ),
            )
            for model_name in predictions
        }
        metric_norm = _shared_log_error_norm(
            [
                jnp.concatenate(
                    [jnp.ravel(values) for values in metrics.values()]
                )
                for metrics in metric_values.values()
            ]
        )

    image = axes[0, 0].imshow(
        target_values.T,
        extent=[
            float(target_t[0]),
            float(target_t[-1]),
            float(target_x[0]),
            float(target_x[-1]),
        ],
        origin="lower",
        aspect="auto",
        cmap=FIELD_CMAP,
        vmin=vmin,
        vmax=vmax,
    )
    axes[0, 0].set_title(
        "Target",
        pad=8,
        fontweight="semibold",
    )
    axes[0, 0].set_ylabel("x")
    axes[1, 0].axis("off")
    axes[1, 0].text(
        0.5,
        0.5,
        r"$|\mathrm{error}|$",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="semibold",
        transform=axes[1, 0].transAxes,
    )
    if nrows == 3:
        axes[2, 0].axis("off")

    err_image = None
    for i, model_name in enumerate(predictions, start=1):
        prediction_x = spec.spatial_coordinates(predictions[model_name])[0]
        axes[0, i].imshow(
            pred_values[model_name].T,
            extent=[
                float(t[0]),
                float(t[-1]),
                float(prediction_x[0]),
                float(prediction_x[-1]),
            ],
            origin="lower",
            aspect="auto",
            cmap=FIELD_CMAP,
            vmin=vmin,
            vmax=vmax,
        )
        err_image = axes[1, i].imshow(
            err_values[model_name].T,
            extent=[
                float(target_t[0]),
                float(target_t[-1]),
                float(target_x[0]),
                float(target_x[-1]),
            ],
            origin="lower",
            aspect="auto",
            cmap=ERROR_CMAP,
            norm=error_norm,
        )
        axes[0, i].set_title(
            model_name
            if column_titles is None
            else column_titles.get(model_name, model_name),
            pad=8,
            fontweight="semibold",
        )
        axes[1, i].set_xlabel("t")
        if metric_values is not None:
            for metric_index, (metric_name, values) in enumerate(
                metric_values[model_name].items()
            ):
                axes[2, i].plot(
                    target_t,
                    jnp.maximum(values, metric_norm.vmin),
                    label=metric_name,
                    color=ERROR_METRIC_COLORS[
                        metric_index % len(ERROR_METRIC_COLORS)
                    ],
                )
            axes[2, i].set_yscale("log")
            axes[2, i].set_ylim(metric_norm.vmin, metric_norm.vmax)
            axes[2, i].set_xlabel("t")
    for ax in axes[0]:
        ax.set_xlabel("t")
    if predictions:
        axes[1, 1].set_ylabel("x")
        if metric_values is not None:
            axes[2, 1].set_ylabel("error")
            legend_handles, legend_labels = axes[2, 1].get_legend_handles_labels()
            axes[2, 0].legend(
                legend_handles,
                legend_labels,
                loc="center",
                frameon=False,
                fontsize=7,
                ncol=2,
                title="Error metrics",
                title_fontsize=10,
                handlelength=2.2,
                columnspacing=1.5,
                labelspacing=0.7,
            )
    fig.colorbar(image, ax=axes[0].tolist(), shrink=0.8)
    if err_image is not None:
        fig.colorbar(err_image, ax=axes[1, 1:].tolist(), shrink=0.8)
    return fig


def plot_2d_final(
    spec,
    t,
    target,
    predictions,
    *,
    time_idx=-1,
    channel=0,
    initial_state=None,
    column_titles=None,
):
    target_coords = spec.spatial_coordinates(target)
    target_y, target_x = target_coords[0], target_coords[1]
    target_t = _downsample_endpoint_aligned(
        jnp.asarray(t),
        target.shape[1],
        axis=0,
    )
    ncols = 1 + len(predictions)
    nrows = 3 if initial_state is not None else 2
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3.0 * ncols, 2.55 * nrows),
        squeeze=False,
        constrained_layout=True,
    )

    target_values = plot_values(target[0, time_idx, :, :, channel], spec)
    vmin = float(jnp.nanmin(target_values))
    vmax = float(jnp.nanmax(target_values))
    pred_values = {
        model_name: plot_values(pred[0, time_idx, :, :, channel], spec)
        for model_name, pred in predictions.items()
    }
    aligned_predictions = {
        model_name: align_prediction_to_target(pred, target)
        for model_name, pred in predictions.items()
    }
    err_values = {
        model_name: jnp.abs(
            plot_values(
                aligned_predictions[model_name][0, time_idx, :, :, channel],
                spec,
            )
            - target_values
        )
        for model_name in predictions
    }
    error_norm = _shared_log_error_norm(err_values.values())
    metric_values = None
    metric_norm = None
    if initial_state is not None:
        metric_values = {
            model_name: trajectory_error_metrics(
                spec,
                initial_state,
                target,
                aligned_predictions[model_name],
            )
            for model_name in predictions
        }
        metric_norm = _shared_log_error_norm(
            [
                jnp.concatenate(
                    [jnp.ravel(values) for values in metrics.values()]
                )
                for metrics in metric_values.values()
            ]
        )

    image = axes[0, 0].imshow(
        target_values,
        extent=[
            float(target_x[0]),
            float(target_x[-1]),
            float(target_y[0]),
            float(target_y[-1]),
        ],
        origin="lower",
        cmap=FIELD_CMAP,
        vmin=vmin,
        vmax=vmax,
    )
    target_time = float(target_t[time_idx])
    axes[0, 0].set_title(
        f"Target\n$t = {target_time:g}$",
        pad=8,
        fontweight="semibold",
    )
    axes[0, 0].set_xlabel("x")
    axes[0, 0].set_ylabel("y")
    axes[1, 0].axis("off")
    axes[1, 0].text(
        0.5,
        0.5,
        r"$|\mathrm{error}|$",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="semibold",
        transform=axes[1, 0].transAxes,
    )
    if nrows == 3:
        axes[2, 0].axis("off")

    prediction_axes = [axes[0, 0]]
    error_axes = []
    err_image = None
    for i, model_name in enumerate(predictions, start=1):
        pred_ax = axes[0, i]
        err_ax = axes[1, i]
        prediction_coords = spec.spatial_coordinates(predictions[model_name])
        prediction_y, prediction_x = prediction_coords[0], prediction_coords[1]
        prediction_axes.append(pred_ax)
        error_axes.append(err_ax)
        pred_ax.imshow(
            pred_values[model_name],
            extent=[
                float(prediction_x[0]),
                float(prediction_x[-1]),
                float(prediction_y[0]),
                float(prediction_y[-1]),
            ],
            origin="lower",
            cmap=FIELD_CMAP,
            vmin=vmin,
            vmax=vmax,
        )
        err_image = err_ax.imshow(
            err_values[model_name],
            extent=[
                float(target_x[0]),
                float(target_x[-1]),
                float(target_y[0]),
                float(target_y[-1]),
            ],
            origin="lower",
            cmap=ERROR_CMAP,
            norm=error_norm,
        )
        pred_ax.set_title(
            model_name
            if column_titles is None
            else column_titles.get(model_name, model_name),
            pad=8,
            fontweight="semibold",
        )
        pred_ax.set_xlabel("x")
        err_ax.set_xlabel("x")
        if metric_values is not None:
            for metric_index, (metric_name, values) in enumerate(
                metric_values[model_name].items()
            ):
                axes[2, i].plot(
                    target_t,
                    jnp.maximum(values, metric_norm.vmin),
                    label=metric_name,
                    color=ERROR_METRIC_COLORS[
                        metric_index % len(ERROR_METRIC_COLORS)
                    ],
                )
            axes[2, i].set_yscale("log")
            axes[2, i].set_ylim(metric_norm.vmin, metric_norm.vmax)
            axes[2, i].set_xlabel("t")

    if predictions:
        axes[1, 1].set_ylabel("y")
        if metric_values is not None:
            axes[2, 1].set_ylabel("error")
            legend_handles, legend_labels = axes[2, 1].get_legend_handles_labels()
            axes[2, 0].legend(
                legend_handles,
                legend_labels,
                loc="center",
                frameon=False,
                fontsize=7,
                ncol=2,
                title="Error metrics",
                title_fontsize=10,
                handlelength=2.2,
                columnspacing=1.5,
                labelspacing=0.7,
            )

    fig.colorbar(image, ax=prediction_axes, shrink=0.8)
    if err_image is not None:
        fig.colorbar(err_image, ax=error_axes, shrink=0.8)
    return fig
