#pragma once

#if USE_CUDA == 1
#include "device/core.hh"
#include "transfer.hh"
#else
#define __device__
#define __forceinline__ inline
#endif

#include "host/core.hh"
#include "extra_functors.hh"