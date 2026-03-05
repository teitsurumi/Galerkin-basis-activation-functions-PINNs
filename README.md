# Galerkin-basis-activation-functions-PINNs

A PyTorch implementation of Galerkin basis activation functions for PINNs

Currently, we have open-sourced the activation functions and the neural network builder. The complete code will be released in the future.

The activation functions include:
- `AdaptiveTanh`
- `DyT`
- `SineActivation`
- `SineActivationT`: Trainable Sine activation function (1 dynamic parameter)
- `SineActivationT3`: Trainable Sine activation function (3 dynamic parameters)
- `DynSine`: An activation function similar to `DyT`
- `PolynomialActivationV2`: Proposed Taylor or vanilla polynomial activation function
- `ChebyshevActivation`: Proposed Chebyshev activation function
- `FourierActivation`: Proposed Fourier activation function


# Acknowledgements

- [hp-VPINN](https://github.com/ehsankharazmi/hp-VPINNs)
- [FourierKAN](https://github.com/GistNoesis/FourierKAN)
- [ChebyshevKAN](https://github.com/OkDevBlog/ChebyshevKAN)
- [DyT](https://github.com/jiachenzhu/DyT)
- [LAAF](https://github.com/AmeyaJagtap/Locally-Adaptive-Activation-Functions-Neural-Networks-)