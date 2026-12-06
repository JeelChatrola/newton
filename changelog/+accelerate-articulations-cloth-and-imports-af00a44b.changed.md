Accelerate default CUDA Featherstone matrix products, XPBD free-body contact steps, Style3D and VBD cloth solves, and native CPU MuJoCo stepping.
Reduce setup time for replicated articulated worlds, state and control allocation, and MJCF and USD imports.
Reduce repeated CPU residual-reduction setup during ImplicitMPM nonlinear solves.
Accelerate the CUDA Steel contact solve for friction patches with contiguous normal rows.
Accelerate USD vertex splitting when each source point has the same normal and UV at every face corner.
Reuse packed kernel arguments for eager CUDA SemiImplicit particle and cloth steps.
