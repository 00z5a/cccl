//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/experimental/stf.cuh>

#include <cstddef>
#include <vector> // IWYU pragma: keep

/**
 * @brief Ensure the buddy allocation is working properly on the different backends
 */

using namespace cuda::experimental::stf;

template <typename ctx_t>
void test_buddy()
{
  ctx_t ctx;
  ctx.set_allocator(block_allocator<buddy_allocator>(ctx));

  std::vector<logical_data<slice<char>>> data;
  for (size_t i = 0; i < 10; i++)
  {
    const size_t s = (1 + (i % 8)) * 1024ULL * 1024ULL;
    auto l         = ctx.logical_data(shape_of<slice<char>>(s));
    data.push_back(l);

    ctx.task(l.write())->*[](cudaStream_t, auto) {};
  }

  ctx.finalize();
}

// A distinct event which is not attached to any stream
class test_event : public event_impl
{
protected:
  test_event() = default;
};

// Merging a freed block with its buddy must keep the dependencies of both blocks
void test_merge_keeps_prereqs()
{
  event_list init_prereqs;
  reserved::buddy_allocator_metadata metadata(1024, init_prereqs);

  event_list alloc_prereqs;
  const auto first  = metadata.allocate(512, alloc_prereqs);
  const auto second = metadata.allocate(512, alloc_prereqs);
  EXPECT(alloc_prereqs.size() == 0);

  using new_event = reserved::handle<test_event, reserved::handle_flags::non_null>;
  event_list first_prereqs{event(new_event())};
  event_list second_prereqs{event(new_event())};
  metadata.deallocate(first, 512, first_prereqs);
  metadata.deallocate(second, 512, second_prereqs);

  // The whole buffer is only available once both blocks are
  event_list whole_prereqs;
  EXPECT(metadata.allocate(1024, whole_prereqs) == 0);
  EXPECT(whole_prereqs.size() == 2);
}

// Split blocks share their dependencies: merging them back must not accumulate duplicates
template <typename Ctx>
void test_prereqs_do_not_accumulate()
{
  Ctx ctx;
  buddy_allocator allocator;
  const data_place place = data_place::current_device();

  size_t first_size = 0;
  for (size_t i = 0; i < 16; i++)
  {
    std::ptrdiff_t s = 1024;
    event_list prereqs;
    void* ptr = allocator.allocate(ctx, place, s, prereqs);
    if (i == 0)
    {
      first_size = prereqs.size();
    }
    EXPECT(prereqs.size() <= first_size + 1);
    prereqs.optimize(ctx);
    allocator.deallocate(ctx, place, prereqs, ptr, static_cast<size_t>(s));
  }

  allocator.deinit(ctx);
  ctx.finalize();
}

int main(int, char**)
{
  test_merge_keeps_prereqs();
  test_prereqs_do_not_accumulate<stream_ctx>();
  test_prereqs_do_not_accumulate<graph_ctx>();
  test_buddy<stream_ctx>();
  test_buddy<graph_ctx>();
  test_buddy<context>();
}
