# Galerkin-basis-activation-functions-PINNs

> [!NOTE]
> A new high-performance PINN package will be released after our new research is published.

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

# Citation

Jia, X., Chen, W., Song, K. et al. A variational alignment principle for designing activation functions in physics-informed neural networks for high-order partial differential equations. Appl. Math. Mech.-Engl. Ed. 47, 2769–2788 (2026). https://doi.org/10.1007/s10483-026-3464-9.

```
@article{Jia2026,
  author  = {Jia, Xin and Chen, Weimin and Song, Kun and Cheng, Ming and Li, Hongyuan and Wang, Shuang},
  title   = {{A variational alignment principle for designing activation functions in physics-informed neural networks for high-order partial differential equations}},
  journal = {Applied Mathematics and Mechanics},
  year    = {2026},
  month   = {dec},
  volume  = {47},
  number  = {12},
  pages   = {2769--2788},
  issn    = {1573-2754},
  doi     = {10.1007/s10483-026-3464-9},
  url     = {https://doi.org/10.1007/s10483-026-3464-9},
  abstract = {Physics-informed neural networks (PINNs) and their variational extensions, including variational physics-informed neural networks (VPINNs), provide flexible tools for solving partial differential equations (PDEs). Standard implementations, however, typically use fixed, generic activation functions that do not reflect the structure of the underlying PDE solution space. This mismatch can produce inefficient approximations in which many parameters represent features that are irrelevant to the target problem, thereby encouraging overparameterization and worsening dimension-dependent computational demands. We address this limitation by introducing a representation-design paradigm based on the Galerkin-basis activation functions. The proposed architecture aligns the representational space of the network with the target solution space before training by embedding the relevant polynomial or the trigonometric structure directly into the activation functions. We further derive an optimal-order criterion in which the preferred representation order depends on the differential order of the PDE and the regularity of the source term. This criterion provides predefined, equation-level alternatives to architectural trials and errors. The numerical experiments show that the function-space alignment improves parameter efficiency and accelerates convergence. For a one-dimensional Poisson problem, for example, the proposed network uses 2 913 parameters rather than 77 761, a 27-fold reduction, while attaining comparable or higher accuracy. These findings support a shift from heuristic overparameterization toward physics-guided, complexity-aware network representations.}
}
```

# Acknowledgements

- [hp-VPINN](https://github.com/ehsankharazmi/hp-VPINNs)
- [FourierKAN](https://github.com/GistNoesis/FourierKAN)
- [ChebyshevKAN](https://github.com/OkDevBlog/ChebyshevKAN)
- [DyT](https://github.com/jiachenzhu/DyT)
- [LAAF](https://github.com/AmeyaJagtap/Locally-Adaptive-Activation-Functions-Neural-Networks-)
