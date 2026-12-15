// macOS fallback for "time -l" when the system clock-rate sysctl is
// unavailable. Read only the launched process's counters, before reaping it.
// cc -O2 scripts/bench/proc_time.c -o build/proc_time
#include <errno.h>
#include <libproc.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 3 || strcmp(argv[1], "-l") != 0) {
        fprintf(stderr, "usage: %s -l executable [args...]\n", argv[0]);
        return 2;
    }
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        return 1;
    }
    if (pid == 0) {
        execvp(argv[2], argv + 2);
        perror("exec");
        _exit(127);
    }
    siginfo_t status;
    while (waitid(P_PID, pid, &status, WEXITED | WNOWAIT) != 0) {
        if (errno == EINTR) continue;
        perror("waitid");
        return 1;
    }
    clock_gettime(CLOCK_MONOTONIC, &end);
    struct rusage_info_v4 info;
    int error = proc_pid_rusage(pid, RUSAGE_INFO_V4, (rusage_info_t *)&info);
    if (error) perror("proc_pid_rusage");
    int exit_status;
    while (waitpid(pid, &exit_status, 0) < 0) {
        if (errno == EINTR) continue;
        perror("waitpid");
        return 1;
    }
    if (error || !info.ri_instructions) return 1;
    double wall = end.tv_sec - start.tv_sec + (end.tv_nsec - start.tv_nsec) * 1e-9;
    fprintf(stderr, "%.2f real\n%llu instructions retired\n%llu cycles elapsed\n",
            wall, info.ri_instructions, info.ri_cycles);
    return WIFEXITED(exit_status) ? WEXITSTATUS(exit_status) : 128 + WTERMSIG(exit_status);
}
