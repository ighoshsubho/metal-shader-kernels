METAL_DIR = metal
HOST_DIR  = host
BUILD_DIR = build

.PHONY: all run run-reduce run-softmax run-topk run-sdpa clean

all: $(BUILD_DIR)/vector_add $(BUILD_DIR)/reduce $(BUILD_DIR)/softmax $(BUILD_DIR)/topk $(BUILD_DIR)/sdpa

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# ── Vector add (pre-compiled metallib) ────────────────────────────────────────
$(BUILD_DIR)/vector_add.air: $(METAL_DIR)/vector_add.metal | $(BUILD_DIR)
	xcrun -sdk macosx metal -c $< -o $@

$(BUILD_DIR)/default.metallib: $(BUILD_DIR)/vector_add.air
	xcrun -sdk macosx metallib $< -o $@

$(BUILD_DIR)/vector_add: $(HOST_DIR)/vector_add_host.swift $(BUILD_DIR)/default.metallib
	swiftc $< -o $@

run: $(BUILD_DIR)/vector_add
	cd $(BUILD_DIR) && ./vector_add

# ── Reduce (compiles .metal from source at runtime) ──────────────────────────
$(BUILD_DIR)/reduce: $(HOST_DIR)/reduce_host.swift $(METAL_DIR)/reduce.metal | $(BUILD_DIR)
	swiftc $(HOST_DIR)/reduce_host.swift -o $@
	cp $(METAL_DIR)/reduce.metal $(BUILD_DIR)/

run-reduce: $(BUILD_DIR)/reduce
	cd $(BUILD_DIR) && ./reduce

# ── Softmax (compiles .metal from source at runtime) ─────────────────────────
$(BUILD_DIR)/softmax: $(HOST_DIR)/softmax_host.swift $(METAL_DIR)/softmax.metal | $(BUILD_DIR)
	swiftc $(HOST_DIR)/softmax_host.swift -o $@
	cp $(METAL_DIR)/softmax.metal $(BUILD_DIR)/

run-softmax: $(BUILD_DIR)/softmax
	cd $(BUILD_DIR) && ./softmax

# ── Top-K (compiles .metal from source at runtime) ───────────────────────────
$(BUILD_DIR)/topk: $(HOST_DIR)/topk_host.swift $(METAL_DIR)/topk.metal | $(BUILD_DIR)
	swiftc -O $(HOST_DIR)/topk_host.swift -o $@
	cp $(METAL_DIR)/topk.metal $(BUILD_DIR)/

run-topk: $(BUILD_DIR)/topk
	cd $(BUILD_DIR) && ./topk

# ── SDPA (compiles .metal from source at runtime) ────────────────────────────
$(BUILD_DIR)/sdpa: $(HOST_DIR)/sdpa_host.swift $(METAL_DIR)/sdpa.metal | $(BUILD_DIR)
	swiftc -O $(HOST_DIR)/sdpa_host.swift -o $@
	cp $(METAL_DIR)/sdpa.metal $(BUILD_DIR)/

run-sdpa: $(BUILD_DIR)/sdpa
	cd $(BUILD_DIR) && ./sdpa

clean:
	rm -rf $(BUILD_DIR)
