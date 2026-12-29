import os
import unittest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from flax import nnx
import jax
import jax.numpy as jnp

from gukno.networks.backbones.fno import (
    FactorizedSpectralConv,
    FNO,
    SpectralConv,
)


def _param_numel(module):
    return sum(
        leaf.size * (2 if jnp.iscomplexobj(leaf) else 1)
        for leaf in jax.tree.leaves(nnx.state(module, nnx.Param))
    )


def _legacy_spectral_conv(layer, v):
    spatial_shape = v.shape[-layer.ndim - 1 : -1]
    n_batch_dims = v.ndim - layer.ndim - 1
    slices = (slice(None),) * n_batch_dims
    v_hat = layer.fft(v, axes=layer.spatial_axes)
    fourier_shape = v_hat.shape[-layer.ndim - 1 : -1]
    if layer.complex_input:
        slices += tuple(
            slice(
                size // 2 - kept // 2,
                size // 2 + (kept + 1) // 2,
            )
            for size, kept in zip(
                fourier_shape,
                layer.n_modes,
                strict=True,
            )
        )
    else:
        slices += tuple(
            slice(
                size // 2 - kept // 2,
                size // 2 + (kept + 1) // 2,
            )
            for size, kept in zip(
                fourier_shape[:-1],
                layer.n_modes[:-1],
                strict=True,
            )
        ) + (slice(0, layer.n_modes[-1]),)
    slices += (slice(None),)

    shifted = jnp.fft.fftshift(v_hat, axes=layer.shift_axes)
    out_truncated = layer.fourier_kernel(shifted[slices])
    out_hat = jnp.zeros(
        v_hat.shape[:-1] + (layer.out_channels,),
        dtype=v_hat.dtype,
    ).at[slices].set(out_truncated)
    out_hat = jnp.fft.ifftshift(out_hat, axes=layer.shift_axes)
    return layer.ifft(out_hat, s=spatial_shape, axes=layer.spatial_axes)


def _legacy_factorized_conv(layer, v):
    outputs = []
    for axis, modes, kernel in zip(
        layer.spatial_axes,
        layer.n_modes,
        layer.fourier_kernels,
        strict=True,
    ):
        spatial_size = v.shape[axis]
        if layer.complex_input:
            v_hat = jnp.fft.fft(v, axis=axis)
            v_hat = jnp.fft.fftshift(v_hat, axes=axis)
            center = v_hat.shape[axis] // 2
            axis_slice = slice(
                center - modes // 2,
                center + (modes + 1) // 2,
            )
        else:
            v_hat = jnp.fft.rfft(v, axis=axis)
            axis_slice = slice(0, modes)

        slices = [slice(None)] * v_hat.ndim
        slices[axis] = axis_slice
        truncated = jnp.moveaxis(v_hat[tuple(slices)], axis, -2)
        out_truncated = jnp.moveaxis(kernel(truncated), -2, axis)
        out_hat = jnp.zeros(
            v_hat.shape[:-1] + (layer.out_channels,),
            dtype=v_hat.dtype,
        ).at[tuple(slices)].set(out_truncated)
        if layer.complex_input:
            out_hat = jnp.fft.ifftshift(out_hat, axes=axis)
            outputs.append(jnp.fft.ifft(out_hat, axis=axis))
        else:
            outputs.append(jnp.fft.irfft(out_hat, n=spatial_size, axis=axis))
    return sum(outputs[1:], start=outputs[0])


class FactorizedSpectralConvTest(unittest.TestCase):
    def test_production_like_complex_standard_packing_preserves_gradients(self):
        layer = SpectralConv(
            4,
            4,
            16,
            complex_input=True,
            rngs=nnx.Rngs(params=11),
        )
        shape = (2, 128, 4)
        x = (
            jax.random.normal(jax.random.key(12), shape)
            + 1j * jax.random.normal(jax.random.key(13), shape)
        )

        def energy(module, value, *, legacy):
            prediction = (
                _legacy_spectral_conv(module, value)
                if legacy
                else module(value)
            )
            return jnp.mean(jnp.real(prediction.conj() * prediction))

        actual = layer(x)
        expected = _legacy_spectral_conv(layer, x)
        actual_input_grad = jax.grad(
            lambda value: energy(layer, value, legacy=False)
        )(x)
        expected_input_grad = jax.grad(
            lambda value: energy(layer, value, legacy=True)
        )(x)
        actual_param_grad = nnx.grad(
            lambda module: energy(module, x, legacy=False),
            argnums=nnx.DiffState(0, nnx.Param),
        )(nnx.clone(layer))
        expected_param_grad = nnx.grad(
            lambda module: energy(module, x, legacy=True),
            argnums=nnx.DiffState(0, nnx.Param),
        )(nnx.clone(layer))

        self.assertTrue(jnp.array_equal(actual, expected))
        self.assertTrue(
            jnp.array_equal(actual_input_grad, expected_input_grad)
        )
        for actual_grad, expected_grad in zip(
            jax.tree.leaves(nnx.state(actual_param_grad, nnx.Param)),
            jax.tree.leaves(nnx.state(expected_param_grad, nnx.Param)),
            strict=True,
        ):
            self.assertTrue(jnp.array_equal(actual_grad, expected_grad))

    def test_standard_mode_packing_matches_legacy_shift_path(self):
        cases = (
            ((2, 15, 2), 7, False),
            ((2, 15, 2), 7, True),
            ((1, 9, 11, 2), (5, 7), False),
            ((1, 9, 11, 2), (5, 7), True),
        )
        for shape, modes, complex_input in cases:
            with self.subTest(shape=shape, complex_input=complex_input):
                layer = SpectralConv(
                    2,
                    3,
                    modes,
                    complex_input=complex_input,
                    rngs=nnx.Rngs(params=0),
                )
                x = jax.random.normal(jax.random.key(1), shape)
                if complex_input:
                    x = x + 1j * jax.random.normal(jax.random.key(2), shape)
                actual = layer(x)
                expected = _legacy_spectral_conv(layer, x)
                self.assertLess(float(jnp.max(jnp.abs(actual - expected))), 1e-6)

    def test_factorized_mode_packing_matches_legacy_shift_path_and_gradient(self):
        for complex_input in (False, True):
            with self.subTest(complex_input=complex_input):
                layer = FactorizedSpectralConv(
                    2,
                    3,
                    (5, 7),
                    complex_input=complex_input,
                    rngs=nnx.Rngs(params=0),
                )
                shape = (1, 9, 11, 2)
                x = jax.random.normal(jax.random.key(3), shape)
                if complex_input:
                    x = x + 1j * jax.random.normal(jax.random.key(4), shape)

                actual = layer(x)
                expected = _legacy_factorized_conv(layer, x)
                self.assertLess(float(jnp.max(jnp.abs(actual - expected))), 1e-6)

                def energy(forward, value):
                    prediction = forward(layer, value)
                    return jnp.mean(jnp.real(prediction.conj() * prediction))

                actual_grad = jax.grad(
                    lambda value: energy(lambda module, u: module(u), value)
                )(x)
                expected_grad = jax.grad(
                    lambda value: energy(_legacy_factorized_conv, value)
                )(x)
                self.assertLess(
                    float(jnp.max(jnp.abs(actual_grad - expected_grad))),
                    1e-6,
                )

    def test_real_2d_shape_and_resolution_invariance(self):
        layer = FactorizedSpectralConv(
            3,
            5,
            (8, 8),
            rngs=nnx.Rngs(params=0),
        )

        first = layer(jnp.ones((2, 16, 20, 3), dtype=jnp.float32))
        second = layer(jnp.ones((2, 24, 28, 3), dtype=jnp.float32))

        self.assertEqual(first.shape, (2, 16, 20, 5))
        self.assertEqual(second.shape, (2, 24, 28, 5))
        self.assertFalse(jnp.issubdtype(first.dtype, jnp.complexfloating))

    def test_complex_2d_shape_and_dtype(self):
        layer = FactorizedSpectralConv(
            2,
            4,
            (8, 8),
            complex_input=True,
            rngs=nnx.Rngs(params=0),
        )
        x = (
            jnp.ones((2, 16, 20, 2), dtype=jnp.float32)
            + 1j * jnp.ones((2, 16, 20, 2), dtype=jnp.float32)
        )

        result = layer(x)

        self.assertEqual(result.shape, (2, 16, 20, 4))
        self.assertTrue(jnp.issubdtype(result.dtype, jnp.complexfloating))

    def test_parameter_count_is_linear_in_modes_per_axis(self):
        standard = SpectralConv(
            8,
            8,
            (8, 8),
            complex_input=True,
            rngs=nnx.Rngs(params=0),
        )
        factorized = FactorizedSpectralConv(
            8,
            8,
            (8, 8),
            complex_input=True,
            rngs=nnx.Rngs(params=0),
        )

        self.assertEqual(_param_numel(standard), 2 * 8 * 8 * 8 * 8)
        self.assertEqual(_param_numel(factorized), 2 * (8 + 8) * 8 * 8)

    def test_fno_selects_factorized_spectral_layers(self):
        model = FNO(
            2,
            4,
            hidden_dim=8,
            modes=8,
            num_layers=1,
            spatial_dims=2,
            spectral_conv_type="factorized",
            norm=None,
            rngs=nnx.Rngs(params=0, dropout=1),
        )

        result = model(jnp.ones((2, 16, 20, 2), dtype=jnp.float32))

        self.assertEqual(result.shape, (2, 16, 20, 4))
        self.assertIsInstance(
            model.hidden_layers.spectral_conv,
            FactorizedSpectralConv,
        )


if __name__ == "__main__":
    unittest.main()
