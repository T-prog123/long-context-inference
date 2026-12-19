#include "../../shared/v1/marlin.cuh"

extern "C" int launch(int variant, int grid, int m, int n, int k,
                      const int4 *x, const int4 *w, const int4 *s, int4 *out,
                      int4 *tmp, int *locks, cudaStream_t stream) {
    switch (variant) {
        CONFIG(2, 128, 4, 4,8,false,2,43)
        CONFIG(3, 128, 4, 4,8,false,4,99)
        CONFIG(4, 128, 2, 4,8,false,4,49)
        default: return cudaErrorInvalidValue;
    }
}
