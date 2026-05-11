import jax.numpy as jnp
import matplotlib.pyplot as plt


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


def plot_predictions(
    spec,
    t,
    target,
    predictions,
    *,
    plot_type="auto",
    time_idx=-1,
    channel=0,
):
    if spec.spatial_dims == 1:
        if plot_type in ("auto", "trajectory"):
            return plot_1d_trajectory(spec, t, target, predictions, channel=channel)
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
            target,
            predictions,
            time_idx=time_idx,
            channel=channel,
        )
    raise ValueError(
        f"Plotting is only implemented for 1D and 2D problems, got {spec.spatial_dims}D."
    )


def plot_1d_final(spec, target, predictions, *, time_idx=-1, channel=0):
    x = spec.spatial_coordinates(target)[0]
    target_values = plot_values(target[0, time_idx, :, channel], spec)
    pred_values = {
        model_name: plot_values(pred[0, time_idx, :, channel], spec)
        for model_name, pred in predictions.items()
    }
    err_values = {
        model_name: jnp.abs(values - target_values)
        for model_name, values in pred_values.items()
    }
    top_values = jnp.concatenate(
        [jnp.ravel(values) for values in (target_values, *pred_values.values())]
    )
    top_vmin = float(jnp.nanmin(top_values))
    top_vmax = float(jnp.nanmax(top_values))
    err_vmax = _positive_vmax(
        max((float(jnp.nanmax(values)) for values in err_values.values()), default=0.0)
    )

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
        x,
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
        axes[0, i].plot(x, target_values, label="Target", color=TARGET_COLOR)
        axes[0, i].plot(
            x,
            pred_values[model_name],
            label=model_name,
            color=PREDICTION_COLOR,
        )
        axes[1, i].plot(
            x,
            err_values[model_name],
            label="|err|",
            color=ERROR_LINE_COLOR,
        )
        axes[0, i].set_title(model_name)
        axes[0, i].set_ylim(top_vmin, top_vmax)
        axes[1, i].set_ylim(0.0, err_vmax)
        axes[1, i].set_xlabel("x")
    if predictions:
        axes[0, 1].legend(frameon=False, fontsize=7)
        axes[1, 1].set_ylabel("|err|")
    return fig


def plot_1d_trajectory(spec, t, target, predictions, *, channel=0):
    x = spec.spatial_coordinates(target)[0]
    ncols = 1 + len(predictions)
    fig, axes = plt.subplots(
        2,
        ncols,
        figsize=(3.25 * ncols, 4.2),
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
        model_name: jnp.abs(values - target_values)
        for model_name, values in pred_values.items()
    }
    err_vmax = _positive_vmax(
        max((float(jnp.nanmax(values)) for values in err_values.values()), default=0.0)
    )

    image = axes[0, 0].imshow(
        target_values.T,
        extent=[float(t[0]), float(t[-1]), float(x[0]), float(x[-1])],
        origin="lower",
        aspect="auto",
        cmap=FIELD_CMAP,
        vmin=vmin,
        vmax=vmax,
    )
    axes[0, 0].set_title("Target")
    axes[0, 0].set_ylabel("x")
    axes[1, 0].axis("off")

    err_image = None
    for i, model_name in enumerate(predictions, start=1):
        axes[0, i].imshow(
            pred_values[model_name].T,
            extent=[float(t[0]), float(t[-1]), float(x[0]), float(x[-1])],
            origin="lower",
            aspect="auto",
            cmap=FIELD_CMAP,
            vmin=vmin,
            vmax=vmax,
        )
        err_image = axes[1, i].imshow(
            err_values[model_name].T,
            extent=[float(t[0]), float(t[-1]), float(x[0]), float(x[-1])],
            origin="lower",
            aspect="auto",
            cmap=ERROR_CMAP,
            vmin=0.0,
            vmax=err_vmax,
        )
        axes[0, i].set_title(model_name)
        axes[1, i].set_title(f"{model_name} |err|")
        axes[1, i].set_xlabel("t")
    for ax in axes[0]:
        ax.set_xlabel("t")
    if predictions:
        axes[1, 1].set_ylabel("x")
    fig.colorbar(image, ax=axes[0].tolist(), shrink=0.8)
    if err_image is not None:
        fig.colorbar(err_image, ax=axes[1, 1:].tolist(), shrink=0.8)
    return fig


def plot_2d_final(spec, target, predictions, *, time_idx=-1, channel=0):
    coords = spec.spatial_coordinates(target)
    y, x = coords[0], coords[1]
    ncols = 1 + len(predictions)
    fig, axes = plt.subplots(
        2,
        ncols,
        figsize=(2.1 * ncols, 4.2),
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
    err_values = {
        model_name: jnp.abs(values - target_values)
        for model_name, values in pred_values.items()
    }
    err_vmax = _positive_vmax(
        max((float(jnp.nanmax(values)) for values in err_values.values()), default=0.0)
    )

    image = axes[0, 0].imshow(
        target_values,
        extent=[float(x[0]), float(x[-1]), float(y[0]), float(y[-1])],
        origin="lower",
        cmap=FIELD_CMAP,
        vmin=vmin,
        vmax=vmax,
    )
    axes[0, 0].set_title("Target")
    axes[0, 0].set_xlabel("x")
    axes[0, 0].set_ylabel("y")
    axes[1, 0].axis("off")

    prediction_axes = [axes[0, 0]]
    error_axes = []
    err_image = None
    for i, model_name in enumerate(predictions, start=1):
        pred_ax = axes[0, i]
        err_ax = axes[1, i]
        prediction_axes.append(pred_ax)
        error_axes.append(err_ax)
        pred_ax.imshow(
            pred_values[model_name],
            extent=[float(x[0]), float(x[-1]), float(y[0]), float(y[-1])],
            origin="lower",
            cmap=FIELD_CMAP,
            vmin=vmin,
            vmax=vmax,
        )
        err_image = err_ax.imshow(
            err_values[model_name],
            extent=[float(x[0]), float(x[-1]), float(y[0]), float(y[-1])],
            origin="lower",
            cmap=ERROR_CMAP,
            vmin=0.0,
            vmax=err_vmax,
        )
        pred_ax.set_title(model_name)
        err_ax.set_title(f"{model_name} |err|")
        pred_ax.set_xlabel("x")
        err_ax.set_xlabel("x")

    fig.colorbar(image, ax=prediction_axes, shrink=0.8)
    if err_image is not None:
        fig.colorbar(err_image, ax=error_axes, shrink=0.8)
    return fig


def _positive_vmax(value):
    return value if value > 0.0 else 1.0
