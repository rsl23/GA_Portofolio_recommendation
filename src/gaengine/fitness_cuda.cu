// Match the rounding and reduction order of the NumPy 2.2 FP64 row statistics.
__device__ __noinline__ double row_sum(const double* values, int count) {
    if (count > 128) {
        const int left = (count / 2) & ~7;
        return __dadd_rn(row_sum(values, left), row_sum(values + left, count - left));
    }
    if (count < 8) {
        double total = -0.0;
        for (int i = 0; i < count; ++i) total = __dadd_rn(total, values[i]);
        return total;
    }
    double partial[8];
    for (int j = 0; j < 8; ++j) partial[j] = values[j];
    const int stop = count & ~7;
    for (int i = 8; i < stop; i += 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) partial[j] = __dadd_rn(partial[j], values[i + j]);
    }
    for (int width = 1; width < 8; width *= 2) {
        for (int j = 0; j < 8; j += width * 2)
            partial[j] = __dadd_rn(partial[j], partial[j + width]);
    }
    for (int i = stop; i < count; ++i) partial[0] = __dadd_rn(partial[0], values[i]);
    return partial[0];
}

__device__ void daily_for_candidate(
    const double* history, const int* offsets, const int* tickers,
    const double* weights, double* result, int sessions, int candidate
) {
    extern __shared__ double daily[];
    __shared__ double mean;
    for (int day = threadIdx.x; day < sessions; day += blockDim.x) {
        double r = 0.0;
        for (int position = offsets[candidate]; position < offsets[candidate + 1]; ++position) {
            r = __dadd_rn(r, __dmul_rn(history[tickers[position] * sessions + day],
                                     weights[position]));
        }
        daily[day] = r;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        mean = __ddiv_rn(row_sum(daily, sessions), (double)sessions);
        double equity = 1.0, peak = 1.0, drawdown = 0.0;
        for (int day = 0; day < sessions; ++day) {
            equity = __dmul_rn(equity, __dadd_rn(1.0, daily[day]));
            if (!isfinite(equity)) {
                drawdown = equity;
                break;
            }
            peak = fmax(peak, equity);
            drawdown = fmin(drawdown, __ddiv_rn(__dsub_rn(equity, peak), peak));
        }
        result[0] = mean;
        result[2] = drawdown;
    }
    __syncthreads();
    for (int day = threadIdx.x; day < sessions; day += blockDim.x) {
        const double diff = __dsub_rn(daily[day], mean);
        daily[day] = __dmul_rn(diff, diff);
    }
    __syncthreads();
    if (threadIdx.x == 0)
        result[1] = __dsqrt_rn(__ddiv_rn(row_sum(daily, sessions), (double)sessions));
}

extern "C" __global__ void fitness_inputs(
    const double* returns, const double* covariance, const int* sectors,
    const int* core, const double* scenarios, const int* account_ticker,
    const long long* account_old, const double* account_price, const double* prices,
    const int* offsets, const int* tickers, const double* weights, const long long* lots,
    double* output, int count, int n_stocks, int n_sessions, int n_scenarios,
    int n_accounts, int n_sectors, int weight_count, int daily_portfolios,
    double old_cash, double initial_wealth, double buy_fee, double sell_fee, double tail_fraction
) {
    extern __shared__ double scratch[];
    __shared__ double cash;
    __shared__ double fees;
    const int candidate = blockIdx.x % count;
    const int kind = blockIdx.x / count;
    const int width = 3 * daily_portfolios + 8;
    double* row = output + candidate * width;
    if (kind < daily_portfolios) {
        daily_for_candidate(returns, offsets, tickers, weights + kind * weight_count,
                            row + kind * 3, n_sessions, candidate);
        return;
    }

    const long long* quantity = lots + candidate * n_stocks;
    const int begin = offsets[candidate], end = offsets[candidate + 1];
    const double* invested = weights + weight_count;
    if (threadIdx.x == 0) {
        cash = old_cash;
        fees = 0.0;
        for (int j = 0; j < n_accounts; ++j) {
            const int ticker = account_ticker[j];
            const long long delta = (ticker >= 0 ? quantity[ticker] : 0) - account_old[j];
            const double traded = __dmul_rn((double)(delta < 0 ? -delta : delta), account_price[j]);
            const double fee = __dmul_rn(traded, delta > 0 ? buy_fee : sell_fee);
            fees = __dadd_rn(fees, fee);
            cash = __dsub_rn(cash, __dadd_rn(__dmul_rn((double)delta, account_price[j]), fee));
        }
    }
    for (int j = begin + threadIdx.x; j < end; j += blockDim.x) {
        double projected = 0.0;
        for (int k = begin; k < end; ++k)
            projected = __dadd_rn(projected, __dmul_rn(invested[k],
                                      covariance[tickers[k] * n_stocks + tickers[j]]));
        scratch[n_scenarios + j - begin] = __dmul_rn(projected, invested[j]);
    }
    __syncthreads();
    for (int scenario = threadIdx.x; scenario < n_scenarios; scenario += blockDim.x) {
        double value = 0.0;
        for (int j = begin; j < end; ++j) {
            const int ticker = tickers[j];
            const double nominal = __dmul_rn((double)quantity[ticker], prices[ticker]);
            value = __dadd_rn(value, __dmul_rn(scenarios[scenario * n_stocks + ticker], nominal));
        }
        scratch[scenario] = __dsub_rn(__ddiv_rn(__dadd_rn(fmax(cash, 0.0), value), initial_wealth), 1.0);
    }
    __syncthreads();
    if (threadIdx.x != 0) return;

    double* risk = row + 3 * daily_portfolios;
    risk[0] = cash;
    risk[1] = fees;
    risk[2] = __ddiv_rn(row_sum(scratch, n_scenarios), (double)n_scenarios);
    for (int j = 0; j < n_scenarios; ++j) {
        const double loss = -scratch[j];
        int k = j;
        while (k > 0 && scratch[k - 1] < loss) {
            scratch[k] = scratch[k - 1];
            --k;
        }
        scratch[k] = loss;
    }
    const double mass = __dmul_rn(n_scenarios, tail_fraction);
    const int whole = (int)mass;
    const double remainder = __dsub_rn(mass, whole);
    double tail = row_sum(scratch, whole);
    if (remainder > 0.0 && whole < n_scenarios)
        tail = __dadd_rn(tail, __dmul_rn(remainder, scratch[whole]));
    risk[3] = __ddiv_rn(tail, mass);
    risk[4] = __dsqrt_rn(fmax(0.0, row_sum(scratch + n_scenarios, end - begin)));
    double core_weight = 0.0, top_stock = 0.0, top_sector = 0.0;
    for (int j = begin; j < end; ++j) {
        if (core[tickers[j]]) core_weight = __dadd_rn(core_weight, invested[j]);
        top_stock = fmax(top_stock, invested[j]);
    }
    for (int sector = 0; sector < n_sectors; ++sector) {
        double weight = 0.0;
        for (int j = begin; j < end; ++j)
            if (sectors[tickers[j]] == sector)
                weight = __dadd_rn(weight, invested[j]);
        top_sector = fmax(top_sector, weight);
    }
    risk[5] = core_weight;
    risk[6] = top_stock;
    risk[7] = top_sector;
}
