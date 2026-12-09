#ifndef PELELM_UTILS_H
#define PELELM_UTILS_H

template <class T>
amrex::Gpu::DeviceVector<T>
convertToDeviceVector(const amrex::Vector<T>& v)
{
  static_assert(
    std::is_trivially_copyable_v<T>, "T must be trivially copyable");
  amrex::Gpu::DeviceVector<T> v_d(v.size());
  // Gpu::copy skips empty ranges: memcpy from an empty vector's null data()
  // is undefined behaviour, even with a zero size.
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, v.begin(), v.end(), v_d.begin());
  return v_d;
}

#endif
