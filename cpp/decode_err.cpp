// decode_err: print the numeric values of cuFile error enums so a status code
// (e.g. 0x1390) can be matched to its name. Compile + run, then find the line
// whose value equals your status code.
#include <cufile.h>
#include <cstdio>

#define P(x) printf("%-42s = %d (0x%x)\n", #x, (int)(x), (unsigned)(int)(x))

int main() {
    printf("target status = 0x1390 (%d)\n", 0x1390);
    P(CU_FILE_SUCCESS);
    P(CU_FILE_INVALID_FILE_TYPE);
    P(CU_FILE_INVALID_FILE_OPEN_FLAG);
    P(CU_FILE_DIO_NOT_SET);
    P(CU_FILE_INVALID_VALUE);
    P(CU_FILE_MEMORY_ALREADY_REGISTERED);
    P(CU_FILE_MEMORY_NOT_REGISTERED);
    P(CU_FILE_PERMISSION_DENIED);
    P(CU_FILE_DRIVER_ALREADY_OPEN);
    P(CU_FILE_HANDLE_NOT_REGISTERED);
    P(CU_FILE_HANDLE_ALREADY_REGISTERED);
    P(CU_FILE_DEVICE_NOT_FOUND);
    P(CU_FILE_INTERNAL_ERROR);
    P(CU_FILE_GETNEWFD_FAILED);
    P(CU_FILE_NVFS_SETUP_ERROR);
    P(CU_FILE_IO_DISABLED);
    P(CU_FILE_BATCH_SUBMIT_FAILED);
    P(CU_FILE_GPU_MEMORY_PINNING_FAILED);
    P(CU_FILE_BATCH_FULL);
    P(CU_FILE_ASYNC_NOT_SUPPORTED);
    P(CU_FILE_IO_MAX_ERROR);
    return 0;
}
