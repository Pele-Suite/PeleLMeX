set(PELE_PHYSICS_EOS_MODEL Fuego)
set(PELE_PHYSICS_CHEMISTRY_MODEL air)
set(PELE_PHYSICS_TRANSPORT_MODEL Simple)
set(PELE_PHYSICS_ENABLE_SPRAY OFF)
set(PELE_PHYSICS_SPRAY_FUEL_NUM 0)
set(PELE_PHYSICS_SPRAY_GCM OFF)
set(PELE_PHYSICS_ENABLE_SOOT OFF)
set(PELE_PHYSICS_ENABLE_RADIATION OFF)
include(BuildExeAndLib)

# PelePhysics' turbulent inflow generator (Support/TurbInflowGenerator), for
# the tests: it writes the turbulence files the cases inject, and turns the
# planes a run dumps back into one. AMReX and PelePhysics' plot file reader.
# A CPU tool: not in GPU builds, which run no tests. Double precision only:
# its read_binary reads doubles into a Vector<Real>, so it does not link in
# single (to fix in PelePhysics).
if(NOT (PELE_ENABLE_CUDA OR PELE_ENABLE_HIP OR PELE_ENABLE_SYCL) AND PELE_PRECISION STREQUAL "DOUBLE")
  set(_turb ${CMAKE_SOURCE_DIR}/Submodules/PelePhysics/Support/TurbInflowGenerator)
  set(_util ${CMAKE_SOURCE_DIR}/Submodules/PelePhysics/Source/Utility)
  add_executable(PeleTurb
    ${_turb}/main.cpp ${_turb}/diag_frame_planes.cpp ${_turb}/turb_box.cpp
    ${_turb}/periodic_plt.cpp ${_turb}/Utilities.cpp
    ${_util}/PltFileManager/PltFileManager.cpp)
  target_include_directories(PeleTurb PRIVATE ${_turb} ${_util}/PltFileManager ${_util}/MeshMap)
  target_link_libraries(PeleTurb PRIVATE AMReX::amrex)
endif()
