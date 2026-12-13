# Evaluate-mode cases: PeleLMeX's terms (advection, diffusion, reactions,
# projections) evaluated once on an initial state, without time stepping.
# DodecaneLu: the dodecane_lu mechanism, the only large one in the tests.
# Not on GPUs, where nothing runs it and dodecane_lu is the slowest
# mechanism to compile.
if(NOT PELE_ENABLE_EB AND PELE_DIM EQUAL 3
   AND NOT (PELE_ENABLE_CUDA OR PELE_ENABLE_HIP OR PELE_ENABLE_SYCL))
  add_subdirectory(DodecaneLu)
endif()
