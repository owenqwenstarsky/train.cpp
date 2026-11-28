# end-to-end test of the command line tools:
# make a tiny model, train with checkpoints, resume from a checkpoint, evaluate (also in chunks), then train on tool
# calling data with the Qwen3.5 chat template (whole and in chunks) and render it
#
# cmake -DMAKE_TINY=<exe> -DTRAINCPP=<exe> -DDATA=<jsonl> -DAGENTIC_DATA=<jsonl> -DQWEN35_TEMPLATE=<jinja> -DWORK=<dir>
#       -P cli_test.cmake

foreach (var MAKE_TINY TRAINCPP DATA AGENTIC_DATA QWEN35_TEMPLATE WORK)
    if (NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is not set")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")

function(run_step name)
    execute_process(COMMAND ${ARGN} RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
    if (NOT rc EQUAL 0)
        message(FATAL_ERROR "${name} failed (${rc})\n${out}\n${err}")
    endif()
    set(LAST_OUTPUT "${out}${err}" PARENT_SCOPE)
endfunction()

function(require_file path)
    if (NOT EXISTS "${path}")
        message(FATAL_ERROR "missing ${path}")
    endif()
endfunction()

set(MODEL "${WORK}/model.gguf")
# untied: the tied tiny model predicts its input token with a very large logit
run_step("make-tiny-model" "${MAKE_TINY}" --out "${MODEL}" --untied)
require_file("${MODEL}")

set(COMMON --model "${MODEL}" --data "${DATA}" --backend cpu --threads 2 --rank 4 --alpha 8
           --seq-len 64 --micro-batch 2 --lr 1e-3 --steps 6 --warmup 2 --cache-dir none --quiet)

# full run with checkpoints every 3 steps
run_step("train" "${TRAINCPP}" train ${COMMON} --out "${WORK}/full.gguf"
         --save-every 3 --checkpoint-dir "${WORK}/ckpt")
require_file("${WORK}/full.gguf")
require_file("${WORK}/full.metrics.jsonl")
require_file("${WORK}/ckpt/step-3/state.gguf")
require_file("${WORK}/ckpt/step-3/adapter.gguf")

file(STRINGS "${WORK}/full.metrics.jsonl" metrics)
list(LENGTH metrics n_metrics)
if (n_metrics LESS 6)
    message(FATAL_ERROR "expected a metrics line per step, got ${n_metrics}")
endif()

# resuming from step 3 gives the same adapter
run_step("resume" "${TRAINCPP}" train ${COMMON} --out "${WORK}/resumed.gguf" --resume "${WORK}/ckpt/step-3")
execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files "${WORK}/full.gguf" "${WORK}/resumed.gguf" RESULT_VARIABLE same)
if (NOT same EQUAL 0)
    message(FATAL_ERROR "the resumed run produced a different adapter")
endif()

# evaluation with and without the adapter
run_step("eval base" "${TRAINCPP}" eval --model "${MODEL}" --data "${DATA}" --backend cpu --threads 2 --cache-dir none)
string(REGEX MATCH "loss[ =:]+([0-9.]+)" _ "${LAST_OUTPUT}")
set(base_loss "${CMAKE_MATCH_1}")
run_step("eval adapter" "${TRAINCPP}" eval --model "${MODEL}" --data "${DATA}" --adapter "${WORK}/full.gguf"
         --backend cpu --threads 2 --cache-dir none)
string(REGEX MATCH "loss[ =:]+([0-9.]+)" _ "${LAST_OUTPUT}")
set(adapter_loss "${CMAKE_MATCH_1}")
if (base_loss STREQUAL "" OR adapter_loss STREQUAL "")
    message(FATAL_ERROR "no loss in the eval output:\n${LAST_OUTPUT}")
endif()
message(STATUS "eval loss: base ${base_loss}, adapter ${adapter_loss}")
if (NOT adapter_loss LESS base_loss)
    message(FATAL_ERROR "training did not lower the loss (${base_loss} -> ${adapter_loss})")
endif()

# evaluation in chunks of 16 tokens gives the loss of whole sequences
run_step("eval chunked" "${TRAINCPP}" eval --model "${MODEL}" --data "${DATA}" --adapter "${WORK}/full.gguf"
         --backend cpu --threads 2 --cache-dir none --chunk-len 16)
string(FIND "${LAST_OUTPUT}" "processed in chunks of 16 tokens" pos)
if (pos EQUAL -1)
    message(FATAL_ERROR "eval did not report its chunks:\n${LAST_OUTPUT}")
endif()
string(REGEX MATCH "loss[ =:]+([0-9.]+)" _ "${LAST_OUTPUT}")
string(SUBSTRING "${CMAKE_MATCH_1}" 0 5 chunked_prefix)
string(SUBSTRING "${adapter_loss}" 0 5 adapter_prefix)
if (NOT chunked_prefix STREQUAL adapter_prefix)
    message(FATAL_ERROR "chunked eval loss ${CMAKE_MATCH_1} differs from ${adapter_loss}")
endif()

# bad input fails with a message
execute_process(COMMAND "${TRAINCPP}" train --model "${MODEL}" --data "${WORK}/missing.jsonl" --out "${WORK}/x.gguf"
                        --backend cpu --steps 1 RESULT_VARIABLE rc ERROR_VARIABLE err OUTPUT_QUIET)
if (rc EQUAL 0)
    message(FATAL_ERROR "training on a missing file succeeded")
endif()

# tool calling data with the Qwen3.5 chat template
set(QMODEL "${WORK}/qwen-template.gguf")
run_step("make-tiny-model qwen" "${MAKE_TINY}" --out "${QMODEL}" --untied --layers 1 --chat-template "${QWEN35_TEMPLATE}")
run_step("render" "${TRAINCPP}" render --model "${QMODEL}" --data "${AGENTIC_DATA}" --line 2 --quiet)
foreach (expected "== line 2, sample 1/2" "== line 2, sample 2/2" "<tool_call>\n<function=read_file>"
                  "<tool_response>\n- buy milk")
    string(FIND "${LAST_OUTPUT}" "${expected}" pos)
    if (pos EQUAL -1)
        message(FATAL_ERROR "render output lacks '${expected}':\n${LAST_OUTPUT}")
    endif()
endforeach()
run_step("train tools" "${TRAINCPP}" train --model "${QMODEL}" --data "${AGENTIC_DATA}" --out "${WORK}/tools.gguf"
         --backend cpu --threads 2 --rank 4 --seq-len 1536 --steps 2 --cache-dir none --quiet)
require_file("${WORK}/tools.gguf")
string(REGEX MATCH "data [^\n]*: ([0-9]+) samples" _ "${LAST_OUTPUT}")
if (NOT CMAKE_MATCH_1 EQUAL 5)
    message(FATAL_ERROR "expected 5 samples from the tool calling data:\n${LAST_OUTPUT}")
endif()

# the same long samples in chunks of 128 tokens
run_step("train tools chunked" "${TRAINCPP}" train --model "${QMODEL}" --data "${AGENTIC_DATA}" --out "${WORK}/tools-chunked.gguf"
         --backend cpu --threads 2 --rank 4 --seq-len 1536 --steps 2 --cache-dir none --chunk-len 128)
require_file("${WORK}/tools-chunked.gguf")
string(FIND "${LAST_OUTPUT}" "processed in chunks of 128 tokens (up to 12 chunks)" pos)
if (pos EQUAL -1)
    message(FATAL_ERROR "train did not report its chunks:\n${LAST_OUTPUT}")
endif()
