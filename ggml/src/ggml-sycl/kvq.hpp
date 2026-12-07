#pragma once

#include "common.hpp"

void ggml_sycl_kvq_fit_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_kvq_attention(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
bool ggml_sycl_kvq_flash_supported(const ggml_tensor * dst);
void ggml_sycl_kvq_flash(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
