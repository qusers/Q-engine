// QGPU's src/core/main.cu without the CUDA handler (rustFEP reference
// tooling; not part of Q). Behaviour otherwise as main.cu at c783d270.
#include <stdio.h>
#include <stdlib.h>

#include <memory>

#include "command_parser.h"
#include "context.h"
#include "cpu_handler.h"

int main(int argc, char* argv[]) {
    CommandParseResult parsed = parse_command(argc, argv);
    if (!parsed.ok) {
        print_command_usage();
        printf(">>> FATAL: %s Exiting...\n", parsed.error.c_str());
        return EXIT_FAILURE;
    }
    if (parsed.command.requested_gpu) {
        printf(">>> FATAL: CPU-only build. Exiting...\n");
        return EXIT_FAILURE;
    }
    std::unique_ptr<Handler> handler = std::make_unique<CpuHandler>();
    handler->initialize(parsed.command);
    handler->run();
    return EXIT_SUCCESS;
}
