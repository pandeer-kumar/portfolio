---
title: "Sandboxing agents that run code: containers vs gVisor vs microVMs, and which escape paths each one blocks"
hook: "A container shares the host's kernel, so one kernel bug can be an escape; gVisor puts a second kernel in user space; a Firecracker microVM gives each sandbox its own kernel behind 50,000 lines of Rust. None of them stops an agent from leaking what it was allowed to reach."
domain: "Security and guardrails"
format: landscape
tags: [sandboxing, agents, containers, gvisor, firecracker]
readTime: "18 min"
date: 2026-12-15
aiGenerated: true
---

An agent that writes and runs code is running untrusted code. The model may write something harmful by mistake, a prompt injection in a web page or a repository may steer it on purpose, and a dependency it installs may be malicious. Whatever runs needs a boundary, so that the worst outcome is a broken sandbox, not a compromised machine or a leaked credential.

There are three main families of boundary. Containers use the host kernel's own isolation features. gVisor intercepts the program's system calls and serves them from a separate kernel written in Go, running in user space. MicroVMs such as Firecracker run each sandbox as a lightweight virtual machine with its own guest kernel. They differ in what an attacker must break to get out, in startup time and overhead, and in compatibility.

This article compares them by escape path: for each way code can get out of or around a sandbox, which boundary stops it. It includes a measurement of what code can see from a plain process, a bubblewrap sandbox and a Docker container on one Linux machine, and ends with the part that no sandbox solves: an agent that is supposed to have network access and credentials can misuse them from inside any boundary.

```mermaid
flowchart TD
    A["Agent's code"] -->|"syscalls go straight to"| C["Container: host kernel, filtered"]
    A -->|"syscalls served by"| G["gVisor: user-space kernel, Sentry"]
    A -->|"syscalls served by"| V["MicroVM: guest kernel"]
    C -->|"escape needs"| C2["A host kernel or runtime bug"]
    G -->|"escape needs"| G2["A Sentry bug, then a host bug via few syscalls"]
    V -->|"escape needs"| V2["A guest kernel bug, then a VMM or KVM bug"]
```

*The three families differ in what sits between the agent's code and the host kernel, and so in how many separate bugs an escape requires.*

## Part 1: What a sandbox for agents must stop

Before comparing technologies, it helps to list what the agent's code might try, deliberately or not.

### The escape paths

- **Kernel exploits.** The code calls the host kernel through system calls. A bug in any reachable kernel path, such as a filesystem, networking or memory-management bug, can give it control of the kernel and so of the whole machine.
- **Runtime exploits.** The software that sets up and enters the sandbox, such as a container runtime, can itself have bugs that leak host resources into the sandbox.
- **Configuration holes.** A writable mount of the host's home directory, the Docker socket mounted inside, privileged mode, broad Linux capabilities or host networking each hand the sandbox a way out without any exploit at all.
- **Network reach.** Code with network access can send data out, reach internal services, or query a cloud provider's instance metadata service for credentials.
- **Secrets inside the sandbox.** API keys in environment variables, tokens in mounted configuration, or credentials the agent was given for its task are readable by anything running inside.
- **Resource exhaustion.** A fork bomb, an infinite loop or a disk filler can deny service to the host or to other sandboxes.
- **Hardware side channels.** Speculative execution and similar attacks can leak data across almost any software boundary.

The first three are about breaking out. The next two are about misusing what the sandbox was legitimately given, and the boundary technology barely affects them. That distinction organizes the rest of the article.

### What the agent needs to do its job

An agent sandbox also has to be usable. Coding agents install packages, run compilers and test suites, start servers, and need a Linux environment that behaves like the one the code will run in. They often need network access to package registries. Some tasks need many sandboxes started quickly, one per task or per user. A boundary that breaks common software or takes seconds to start will be bypassed by the people who have to use it.

> **What to remember:** Agent code can escape through kernel bugs, runtime bugs or loose configuration, or misuse what it was given: network access, secrets and resources. Isolation technology addresses the first group; the second depends on what is placed inside the sandbox.

## Part 2: Containers and OS-level sandboxes

Containers are the default and the cheapest boundary. Their security rests entirely on the host kernel.

### What a container is

A Linux container is an ordinary process with restrictions applied by the kernel. The Firecracker paper's summary lists the tools: control groups for resource limits; namespaces, which give the process its own view of process IDs, users, mounts and network interfaces; seccomp-bpf, which limits which system calls it may make and with which arguments; and chroot, giving it an isolated filesystem. Different container implementations combine these differently, and the paper names seccomp-bpf as the most important security boundary among them.

The trade-off is in that last point. A container's code talks to the real host kernel, and seccomp decides which of the kernel's several hundred system calls it may use. Docker's default seccomp profile is an allowlist that denies around 44 system calls out of more than 300, which its documentation describes as moderately protective while keeping wide compatibility. Everything still allowed is kernel attack surface. The Firecracker authors cite measurements that a typical Ubuntu installation needs 224 system calls and 52 distinct ioctl calls, plus the /proc and /sys interfaces, which shows how much a general-purpose sandbox must allow.

### Measuring what code can see

The same read-only probe script was run three ways on one Linux machine: as a plain process, inside a bubblewrap sandbox with all namespaces unshared and only /usr mounted read-only, and in a default Docker container with networking disabled:

```python
# Run the same probe as a plain process, under bubblewrap, and in a Docker container; time each start.
layers = {
  "plain process": ["sh", f"{here}/probe.sh"],
  "bubblewrap (new namespaces, read-only /usr, no network)": [
      "bwrap", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
      "--symlink", "usr/lib", "/lib64", "--proc", "/proc", "--dev", "/dev", "--ro-bind", here, "/probe",
      "--unshare-all", "--die-with-parent", "sh", "/probe/probe.sh"],
  "docker, default runc profile": [
      "docker", "run", "--rm", "--network", "none", "-e", f"HOSTHOME={home}", "-v", f"{here}:/probe:ro",
      "alpine:3.23", "sh", "/probe/probe.sh"],
}
```

```text
== plain process   (start to exit 15 ms)
   kernel        the host kernel
   seccomp mode  0  (0 none, 2 filter)
   capabilities  0 effective
   pids visible  2591
   net ifaces    13 visible
   host home     readable
== bubblewrap (new namespaces, read-only /usr, no network)   (start to exit 7 ms)
   kernel        the host kernel
   seccomp mode  0  (0 none, 2 filter)
   capabilities  0 effective
   pids visible  5
   net ifaces    none (no /sys, empty network namespace)
   host home     not visible
== docker, default runc profile   (start to exit 392 ms)
   kernel        the host kernel
   seccomp mode  2  (0 none, 2 filter)
   capabilities  14 effective
   pids visible  4
   net ifaces    1 visible
   host home     not visible
```

Both sandboxes hide the host's processes, network interfaces and home directory; namespaces and mounts do that well. Docker also applies a seccomp filter (mode 2), which this bubblewrap invocation did not. And the container's process runs as root inside its namespaces with 14 capabilities, Docker's default set, while the other two have none.

The first line is the important one. In all three cases the code is running on the host kernel. Every protection shown is a rule that kernel enforces on itself. If the code finds a bug in a kernel path it can still reach, the rules no longer apply.

### When containers have been escaped

Container escapes come in the forms listed in Part 1, and real vulnerabilities exist for each:

- **Runtime bugs.** CVE-2019-5736 let a process running as root inside a container overwrite the host's runc binary, the program that starts containers, through mishandled file descriptors related to /proc/self/exe, and so obtain root on the host. CVE-2024-21626, in runc 1.1.11 and earlier, leaked an internal file descriptor so that a new container process could start with its working directory in the host filesystem, giving access to it and, in variants, allowing host binaries to be overwritten.
- **Kernel bugs.** CVE-2022-0185 was a heap buffer overflow in the Linux kernel's filesystem context code that let a local user escalate privileges. It was reachable by an unprivileged user when unprivileged user namespaces were enabled, which is the configuration many sandboxes rely on.

The pattern is that a container escape needs one bug in a large, shared, C-language kernel or in the runtime, and there have been many.

### Hardening a container

Containers can be made considerably tighter, and each step removes attack surface:

- Run as a non-root user inside the container, and use rootless mode or user namespaces so container root is not host root.
- Drop all capabilities and add back only what is needed; never use privileged mode.
- Keep the default seccomp profile or tighten it; never disable it.
- Mount the root filesystem read-only, with a small writable scratch area.
- Never mount the Docker socket or host directories with secrets.
- Set memory, CPU and process-count limits.

Each of these is a single line of configuration, and each one that is skipped is a path out that needs no exploit at all. Hardening reduces the reachable kernel surface and closes configuration holes. It does not change the fundamental point: the boundary is the host kernel.

### OS sandboxes for local agents

Local coding agents often use lighter OS-level sandboxes on the developer's own machine. Claude Code's documentation, for instance, describes Bash sandboxing that runs the agent's shell commands under operating-system limits on which files they can write and which network destinations they can reach. The same documentation is explicit that this is not a security boundary: anyone who can choose the commands the agent runs, for example through a malicious repository, can get around it, for instance by having the agent rerun a command outside the sandbox. To limit what the agent itself can reach, it recommends running it in a container or virtual machine. Lightweight sandboxes reduce accidents; they are not designed to stop an adversary.

```mermaid
flowchart LR
    P["Agent process"] -->|"namespaces"| N["Own view of PIDs, mounts, network"]
    P -->|"seccomp"| S["About 44 of 300+ syscalls denied"]
    P -->|"cgroups"| R["CPU, memory, process limits"]
    N -->|"all enforced by"| K["Shared host kernel"]
    S -->|"all enforced by"| K
    R -->|"all enforced by"| K
    K -->|"one kernel bug"| E["Escape to host"]
```

*Every container protection is the host kernel restricting itself, so a reachable kernel bug defeats all of them at once.*

> **What to remember:** Containers isolate with namespaces, seccomp and cgroups, all enforced by the shared host kernel; the probe saw the host kernel from every layer. Real escapes have come through runc (CVE-2019-5736, CVE-2024-21626) and the kernel (CVE-2022-0185). Lightweight OS sandboxes reduce accidents but are explicitly not security boundaries.

## Part 3: gVisor, a kernel in user space

gVisor moves most of the kernel's interface out of the host kernel and into a separate program.

### How it works

gVisor's documentation describes it as an application kernel that implements a Linux-like interface, written in the memory-safe language Go and running in user space. It ships as an OCI runtime called runsc, so it plugs into Docker and Kubernetes in place of runc. Inside the sandbox, the application's system calls are intercepted and handled by gVisor's kernel, called the Sentry, rather than by the host kernel. The documentation calls this a third approach, neither a system call filter nor a virtual machine: it can be thought of as a merged guest kernel and virtual machine monitor, or as "seccomp on steroids".

The security design has two principles. First, the application cannot craft arguments for host system calls directly: it talks only to the Sentry, which implements the system call interface itself. Second, the Sentry's own access to the host is minimized. The documentation lists what it may do: talk to a separate Gofer process that manages the container's filesystem and hands over file descriptors; make a minimal set of host system calls that does not include creating sockets or opening files in the default configuration, covering things like duplicating and closing descriptors, synchronization, timers and signals; and read and write packets on a virtual network device. The Sentry itself runs in an empty mount namespace under a restrictive seccomp filter.

An escape therefore needs two steps: compromise the Sentry through a bug in its implementation of Linux, then exploit the host through the small set of system calls the Sentry is allowed, which is a much smaller and better-exercised surface than the full kernel interface.

### Costs

The documentation names the trade-offs directly: reduced application compatibility and higher per-system-call overhead. Because the Sentry reimplements Linux rather than running it, some system calls and kernel features are missing or behave differently, and workloads that make many system calls, such as heavy file I/O or many small network operations, run slower. In exchange, gVisor keeps a process-like resource model: no fixed guest memory to reserve, and fast startup. The documentation notes the contrast with machine virtualization, which struggles to reach high density, while gVisor may perform poorly for system-call-heavy workloads.

It also notes what gVisor does not cover. It generally does not protect against hardware side channels, though it can make exploits that need direct host system calls harder. And it is not a substitute for a secure architecture: an attacker does not need to escape a sandbox if there is an exploitable network service on the host reachable from inside.

```mermaid
sequenceDiagram
    participant A as Agent code
    participant S as Sentry, user-space kernel
    participant G as Gofer
    participant H as Host kernel
    A->>S: open, read, write, socket
    S->>S: implement the syscall itself
    S->>G: request a file descriptor
    G->>H: open the file on the host
    G-->>S: descriptor
    S->>H: small allowed set: read, write, futex, timers
    Note over A,H: the agent never calls the host kernel directly
```

*In gVisor the agent's system calls end at the Sentry; only a small, filtered set of calls from the Sentry and the Gofer reach the host kernel.*

> **What to remember:** gVisor serves system calls from the Sentry, a Go kernel in user space, so an escape needs a Sentry bug and then a host bug through a small allowed set of calls. It costs compatibility and per-syscall speed, keeps fast startup and density, and does not address hardware side channels.

## Part 4: MicroVMs and Firecracker

Virtual machines put a hardware-enforced boundary between the sandbox and the host. MicroVMs make that boundary cheap enough to use per task.

### Moving the boundary

In a virtual machine the code runs on its own guest kernel. The Firecracker paper puts the security consequence simply: containers depend directly on the kernel's sandboxing, while virtualization relies on the security of the virtual machine monitor (VMM), the host program that emulates the VM's devices. A kernel exploit inside the VM compromises only the guest kernel. To reach the host, the attacker must then break the VMM or the hypervisor's interface.

Traditional VMMs make that second step less reassuring than it sounds. The paper gives QEMU as the example: over 1.4 million lines of code, able to use up to 270 distinct system calls, more than any other package on Ubuntu 15.04, with the KVM code in Linux adding another 120,000 lines. A large emulator of legacy hardware is itself a large attack surface.

### Firecracker's minimal VMM

Firecracker, built at AWS and used for Lambda and Fargate, keeps KVM for hardware virtualization and replaces QEMU with a minimal VMM written in Rust: about 50,000 lines, 96% fewer than QEMU. It emulates very few devices: network and block devices through virtio, a serial port, and partial support for the i8042 keyboard controller, whose driver is under 50 lines of Rust. There is no BIOS, no USB, no video or audio.

Around the VMM sits a second layer, the jailer. Before booting the guest it puts Firecracker into a chroot containing only the Firecracker binary, the network device, cgroup controls and the VM's own resources; isolates it in PID and network namespaces; drops privileges; and applies a seccomp profile that allows 24 system calls, each with argument filtering, and 30 ioctls, 22 of them required by KVM. An escape thus needs a guest kernel exploit, then a bug in Firecracker's small device emulation or in KVM, and then a way out of the jailer's container.

### Overhead

The paper reports that with a minimal guest kernel configuration, a Firecracker microVM has less than 5 MB of memory overhead, boots to application code in under 125 milliseconds, and can be created at up to 150 per second per host. That is slower than a container's start, which the probe measured at about 400 milliseconds including Docker's own overhead, only in a narrow sense: both are fast enough to start a sandbox per agent task, which is the property that matters.

The costs are different in kind. Each microVM needs its own guest kernel and root filesystem image, a guest memory size chosen up front, and tooling to get files and commands in and out, since the VM shares nothing with the host by default. Running nested inside another virtual machine, as on many cloud instances, requires nested virtualization support.

### Side channels need host-level work

The Firecracker paper is candid that no single layer stops microarchitectural side channels such as Spectre, Meltdown and Zombieload, and that mitigations must be built into several layers. Its published guidance for production deployments includes disabling simultaneous multithreading, so two tenants never share a physical core's hyperthreads; checking that the host kernel's mitigations are on, including page-table isolation and cache flushes against L1 Terminal Fault; disabling swap and memory deduplication; avoiding shared files between tenants, to prevent cache-timing attacks; and hardware choices against RowHammer. The authors say they consider all of these necessary in a public cloud and enable them in Lambda and Fargate, while acknowledging the performance cost and that less demanding environments may choose otherwise.

The point for agent sandboxes is that a microVM's side-channel resistance is a property of how the host is configured, not of the VMM alone. A team running microVMs on hosts with hyperthreading enabled and default settings has the VM boundary for kernel exploits but not for these attacks.

```mermaid
flowchart TD
    A["Agent code"] -->|"syscalls"| GK["Guest kernel"]
    GK -->|"virtio net and block, serial"| FC["Firecracker VMM, about 50k lines of Rust"]
    FC -->|"runs inside"| J["Jailer: chroot, namespaces, 24 syscalls"]
    J -->|"KVM ioctls"| HK["Host kernel with KVM"]
    GK -->|"escape step 1"| X1["Guest kernel bug"]
    FC -->|"escape step 2"| X2["VMM or KVM bug"]
    J -->|"escape step 3"| X3["Jailer bypass"]
```

*A Firecracker escape needs a chain: guest kernel, then the small VMM or KVM, then the jailer that confines the VMM itself.*

> **What to remember:** A microVM gives the agent its own guest kernel, so escaping needs a guest exploit plus a VMM or KVM bug. Firecracker's VMM is about 50,000 lines of Rust with a handful of devices, jailed with 24 allowed syscalls, and boots in under 125 ms with under 5 MB of overhead.

## Part 5: Which escape paths each one blocks, and what none of them do

With the three families described, the comparison can be made escape path by escape path.

### The matrix

| Escape path | Hardened container | gVisor | Firecracker microVM |
|---|---|---|---|
| Host kernel bug in a reachable syscall | Exposed: code calls the host kernel | Blocked unless the Sentry is also compromised | Blocked: code calls the guest kernel |
| Container runtime bug (runc-style) | Exposed | Different runtime (runsc); its own bugs instead | Different runtime; its own bugs instead |
| Bug in the isolation layer itself | Kernel namespaces and seccomp | Sentry, then a narrow host syscall set | Guest kernel, then VMM or KVM, then jailer |
| Misconfiguration: host mounts, sockets, privileges | Exposed if configured | Exposed if configured | Exposed if configured |
| Network exfiltration, internal services, cloud metadata | Depends on network policy | Depends on network policy | Depends on network policy |
| Secrets placed inside the sandbox | Readable | Readable | Readable |
| Resource exhaustion | cgroup limits | cgroup limits plus its own resource model | Fixed VM size plus host limits |
| Hardware side channels | Not addressed | Generally not addressed | Partly; depends on host mitigations |
| Compatibility with ordinary Linux software | Full | Most; some syscalls and features missing | Full, with a real guest kernel |
| Startup and density | Fastest, densest | Fast, process-like | Fast for a VM; fixed memory per sandbox |

The table is a summary of the mechanisms described above, not a measurement. Its first rows are where the families differ: how many independent bugs an attacker needs, and how large the code they must find them in. Everything from the misconfiguration row down is the same across all three, because it depends on what the sandbox is given, not how it is built.

### What isolation does not solve

This is the part most agent deployments get wrong. An agent sandbox is useful because the agent can do things inside it: run code, reach the network, use credentials for the task. A prompt injection that takes control of the agent does not need to escape anything. It uses those same permissions from inside.

- **Network egress.** If the sandbox can reach the internet, code inside can send data anywhere. The control is an egress policy: deny by default, allow specific hosts such as package registries, and route traffic through a proxy that logs and enforces it. Block cloud metadata endpoints and internal networks explicitly.
- **Credentials.** Any secret in the sandbox's environment or files can be read and sent out. Give the sandbox short-lived, narrowly scoped credentials, or keep credentials outside and have a broker perform privileged actions on the agent's behalf.
- **Data in the sandbox.** A sandbox containing the user's private repository holds exactly what an attacker wants. Isolation protects the host, not the data placed in the box. Put in only the files the task needs, and treat everything inside as exposed to whatever code runs there.
- **Side effects outside.** An agent with permission to push to a repository, send messages or call an API can do harm through those channels with no escape at all. Those actions need their own approval and limits.

```mermaid
flowchart LR
    I["Injected instructions"] -->|"agent follows them"| A["Agent inside the sandbox"]
    A -->|"allowed network"| N["Sends data out"]
    A -->|"secrets in env"| S["Reads and leaks keys"]
    A -->|"allowed tools"| T["Pushes, posts, calls APIs"]
    N -->|"no escape needed"| H["Harm"]
    S -->|"no escape needed"| H
    T -->|"no escape needed"| H
```

*An agent that has been taken over misuses what it was given; the strongest isolation boundary does not affect any of these paths.*

### Sandbox lifecycle: fresh, short-lived, disposable

How sandboxes are created and discarded matters as much as their type. A sandbox that persists across tasks accumulates state an attacker can use: a backdoored package installed during one task is still there for the next, and a file planted by one user's agent is visible to another's if the sandbox is shared. The safer pattern is a fresh sandbox per task, or at least per user and session, created from a known clean image and destroyed when the task ends. Fast startup is what makes this affordable, and it is one of the main reasons Firecracker's sub-125-millisecond boot and gVisor's process-like start matter for agents.

Disposable sandboxes also simplify everything else. Resource limits can be generous for a short-lived box because the damage is bounded by its lifetime. Logs of what ran in each sandbox map cleanly to one task, which makes reviewing an incident possible. And results leave the sandbox through one deliberate channel, such as a diff, an artifact or a pull request, which can be reviewed before it touches anything that lasts.

### Choosing

A reasonable way to choose, from the mechanisms above:

1. **Code the developer runs locally and mostly trusts**, such as a coding agent in their own repository: an OS-level sandbox to prevent accidents, plus permission prompts for risky actions, accepting that it is not a hard boundary. For untrusted repositories, run the whole agent in a container or VM, as Claude Code's documentation advises.
2. **Multi-tenant services running arbitrary user or model code**: a boundary that does not share the host kernel with the code, meaning gVisor or a microVM. Choose gVisor when density, fast start and a process-like resource model matter and the workloads tolerate its compatibility limits; choose microVMs when full Linux compatibility matters or the strongest separation between tenants is required.
3. **Always, whatever the boundary**: default-deny network egress with an allowlist, no long-lived secrets inside, resource limits, a fresh sandbox per task or per user, and logs of what ran.

> **What to remember:** Containers, gVisor and microVMs differ in how many bugs an escape needs, not in what an agent can do with the access it was given. Pick the boundary by trust level and compatibility needs, and always add default-deny egress, short-lived scoped credentials, resource limits and fresh sandboxes per task.

## Trade-offs and limitations

- The probe ran on one Linux host with one Docker configuration and one bubblewrap command line; gVisor and Firecracker were not installed there, so they were not measured. Timings include tool overheads and vary by machine.
- The escape-path table summarizes mechanisms from the cited documentation and papers; it is not the result of testing exploits, and each runtime's real exposure depends on version, configuration and the host kernel.
- Firecracker's figures come from its 2020 paper with a minimal guest configuration; a guest image with a full distribution boots more slowly and uses more memory.
- gVisor and microVMs replace one runtime's bugs with another's. Fewer lines and a narrower interface reduce risk; they do not make the sandbox infallible, and all three families have had vulnerabilities.
- Defenses against hardware side channels mostly live in the host kernel, firmware and CPU configuration, and are largely independent of the sandbox type.

## Common misconceptions or mistakes

- **"Docker is a security boundary for untrusted code."** It is a set of host-kernel restrictions; a reachable kernel or runtime bug defeats it, as several runc and kernel CVEs have shown.
- **"A VM is automatically safer than gVisor."** gVisor's documentation argues that the VMM and device emulation are attack surface too; a small VMM like Firecracker's is what makes the VM boundary strong, not virtualization itself.
- **"A strong sandbox makes a hijacked agent harmless."** The agent's network access, credentials and tool permissions work the same from inside any sandbox; egress and credential controls are separate work.
- **"The local agent sandbox stops a malicious repository."** Lightweight OS sandboxes are documented as not being security boundaries; use a container or VM for untrusted code.

## Sources

- Agache et al., "Firecracker: Lightweight Virtualization for Serverless Applications" (NSDI 2020): https://www.usenix.org/conference/nsdi20/presentation/agache
- gVisor documentation, "What is gVisor?": https://gvisor.dev/docs/
- gVisor documentation, "Security Model": https://gvisor.dev/docs/architecture_guide/security/
- Docker documentation, "Seccomp security profiles for Docker": https://docs.docker.com/engine/security/seccomp/
- CVE-2019-5736, runc host binary overwrite: https://nvd.nist.gov/vuln/detail/CVE-2019-5736
- CVE-2024-21626, runc file descriptor leak: https://nvd.nist.gov/vuln/detail/CVE-2024-21626
- CVE-2022-0185, Linux kernel filesystem context overflow: https://nvd.nist.gov/vuln/detail/CVE-2022-0185
- Claude Code documentation, "Bash sandboxing overview": https://code.claude.com/docs/en/sandboxing
