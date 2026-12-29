// Included by cuda.cu after the CUDA reduction helpers.
__global__ void gram_kernel(const __grid_constant__ grouped::Group batch, float* workspace) {
    const int id = blockIdx.y;
    const auto& item = batch.items[id];
    const int row = blockIdx.x / batch.gram_rank, col = blockIdx.x % batch.gram_rank;
    if (!item.update.orthogonal || row > col || col >= item.rank)
        return;
    const bool second = blockIdx.z != 0;
    const int width = second ? item.o : item.d;
    const float* matrix = item.state + (second ? item.d * item.rank : 0);
    float dot = 0;
    for (int k = threadIdx.x; k < width; k += block)
        dot += matrix[row * width + k] * matrix[col * width + k];
    __shared__ float partial[block / 32];
    dot = block_sum(dot, partial);
    if (threadIdx.x == 0) {
        float* gram = workspace + (2 * id + int(second)) * grouped::gram_stride;
        gram[row * item.rank + col] = dot - float(row == col);
        if (col != row)
            gram[col * item.rank + row] = dot;
    }
}

template <class T>
__global__ void grouped_kernel(const __grid_constant__ grouped::Group batch, const float* workspace,
                               int* status) {
    __shared__ float previous[grouped::tile * grouped::max_rank];
    const int id = batch.owner(blockIdx.x);
    const auto& item = batch.items[id];
    const grouped::Tile part(item, blockIdx.x);
    const int rank = item.rank, n = item.size();
    const int col = threadIdx.x % grouped::tile;
    const bool valid = part.first + col < part.width;
    const Update update = item.update;
    const bool correction = update.orthogonal != 0;
    if (correction) {
        for (int j = threadIdx.x; j < rank * grouped::tile; j += block)
            if (valid)
                previous[j] = item.state[part.index(j / grouped::tile, col)];
        __syncthreads();
    }
    if (valid) {
        for (int j = threadIdx.x; j < rank * grouped::tile; j += block) {
            const int row = j / grouped::tile, i = part.index(row, col);
            float extra = 0;
            if (correction) {
                const auto gram = workspace + (2 * id + part.matrix) * grouped::gram_stride;
                extra = grouped::regularization(gram, previous, rank, row, col, update.orthogonal);
            }
            if (!grouped::adam(item.state, n, i, update, extra))
                atomicOr(status, 1);
            if constexpr (std::is_same_v<T, BF16>)
                static_cast<BF16*>(item.cache)[i] = BF16(item.state[i]);
        }
    }
    // Gates have no orthogonality penalty and are always stored in FP32.
    if (int(blockIdx.x) == item.begin && int(threadIdx.x) < rank) {
        if (!grouped::adam(item.state, n, n - rank + threadIdx.x, update, 0))
            atomicOr(status, 1);
    }
}
