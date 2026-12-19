#include "../../shared/v1/marlin.cuh"

extern "C" int launch(int variant, int grid, int m, int n, int k,
                      const int4 *x, const int4 *w, const int4 *s, int4 *out,
                      int4 *tmp, int *locks, cudaStream_t stream) {
    switch (variant) {
        CONFIG(0, 256, 4,16,4,false,4,99)
        CONFIG(1, 128, 4, 8,4,false,4,50)
        default: return cudaErrorInvalidValue;
    }
}
