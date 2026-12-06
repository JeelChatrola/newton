Speed up repeated sensor camera renders on CUDA by reusing image views and packed Warp launches. Large CPU images can render independent pixel ranges on multiple cores.
