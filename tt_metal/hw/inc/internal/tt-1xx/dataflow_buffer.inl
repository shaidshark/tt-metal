// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// This file is #include-d at the bottom of dataflow_buffer.h for WH/BH only.
// On WH/BH, DataflowBuffer is a thin wrapper over LocalCBInterface (identical to a CircularBuffer).
// read_in / write_out are not available. finish() is a no-op.

#ifndef ARCH_QUASAR

#include "stream_io_map.h"

namespace experimental {

inline DataflowBuffer::DataflowBuffer(uint16_t logical_dfb_id)
    : local_dfb_interface_(get_local_cb_interface(logical_dfb_id)), logical_dfb_id_(logical_dfb_id) {}

inline uint32_t DataflowBuffer::get_entry_size() const { return local_dfb_interface_.fifo_page_size; }

inline uint32_t DataflowBuffer::get_stride_size() const { return local_dfb_interface_.fifo_page_size; }

// Producer: spin until there is space for num_entries pages
inline void DataflowBuffer::reserve_back_impl(uint16_t num_entries) {
    while (
        (local_dfb_interface_.fifo_num_pages -
         static_cast<uint16_t>(*get_cb_tiles_received_ptr(logical_dfb_id_) - *get_cb_tiles_acked_ptr(logical_dfb_id_))) <
        num_entries) {
    }
}

// Producer: signal that num_entries pages are ready and advance the write pointer
inline void DataflowBuffer::push_back_impl(uint16_t num_entries) {
    *get_cb_tiles_received_ptr(logical_dfb_id_) += num_entries;

    local_dfb_interface_.fifo_wr_ptr += num_entries * local_dfb_interface_.fifo_page_size;
    if (local_dfb_interface_.fifo_wr_ptr == local_dfb_interface_.fifo_limit) {
        local_dfb_interface_.fifo_wr_ptr -= local_dfb_interface_.fifo_size;
    }
}

// Consumer: spin until num_entries pages are available
inline void DataflowBuffer::wait_front_impl(uint16_t num_entries) {
    while (
        static_cast<uint16_t>(*get_cb_tiles_received_ptr(logical_dfb_id_) - *get_cb_tiles_acked_ptr(logical_dfb_id_)) <
        num_entries) {
    }
}

// Consumer: signal that num_entries pages have been consumed and advance the read pointer
inline void DataflowBuffer::pop_front_impl(uint16_t num_entries) {
    *get_cb_tiles_acked_ptr(logical_dfb_id_) += num_entries;

    local_dfb_interface_.fifo_rd_ptr += num_entries * local_dfb_interface_.fifo_page_size;
    if (local_dfb_interface_.fifo_rd_ptr == local_dfb_interface_.fifo_limit) {
        local_dfb_interface_.fifo_rd_ptr -= local_dfb_interface_.fifo_size;
    }
}

// WH/BH has no tile counters to drain — finish is a no-op
inline void DataflowBuffer::finish_impl() {}

// Return the current write pointer (byte address)
inline uint32_t DataflowBuffer::get_write_ptr_impl() const { return local_dfb_interface_.fifo_wr_ptr; }

// Return the current read pointer (byte address)
inline uint32_t DataflowBuffer::get_read_ptr_impl() const { return local_dfb_interface_.fifo_rd_ptr; }

}  // namespace experimental

#endif  // !ARCH_QUASAR
