#include "../../shared/v1/marlin.cuh"

extern "C" int launch(int variant, int grid, int m, int n, int k,
                      const int4 *x, const int4 *w, const int4 *s, int4 *out,
                      int4 *tmp, int *locks, cudaStream_t stream) {
    switch (variant) {
        CONFIG(5, 256, 1, 8,8,true,4,44)
        CONFIG(6, 128, 1, 4,8,true,4,25)
        CONFIG(7, 128, 1, 8,4,true,4,22)
        default: return cudaErrorInvalidValue;
    }
}
