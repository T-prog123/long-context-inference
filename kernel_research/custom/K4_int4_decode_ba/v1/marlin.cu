#include "../../shared/v1/marlin.cuh"

extern "C" int launch(int variant, int grid, int m, int n, int k,
                      const int4 *x, const int4 *w, const int4 *s, int4 *out,
                      int4 *tmp, int *locks, cudaStream_t stream) {
    switch (variant) {
        CONFIG(6, 128, 1, 4,8,true,4,25)
        default: return cudaErrorInvalidValue;
    }
}
