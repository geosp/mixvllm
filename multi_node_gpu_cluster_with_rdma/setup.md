# Multi-Node GPU Cluster with RDMA Setup Guide

Current two-node DGX Spark serving setup (December 2026). The second direct cable adds an
independent RoCE rail to the primary mesh. Management, NFS and bootstrap remain on their existing
networks. See [the performance baseline](../docs/performance-baseline-2026-12.md) for measured gains
and [Docker configuration](../docker/README.md) for the serving launcher.

## Topology and requirements

- Two GB10 DGX Sparks, DGX OS 7.6, ARM64, kernel 6.17.0-1032-nvidia, driver 595.99.02.
- Two connected RDMA paths (each sustained approximately 98 Gb/s in the tests) between the nodes, `rdma` and perftest (`ib_write_bw`).
- Working management SSH, the primary RDMA NFS export/mount, and local console access or a
  management connection independent of the RDMA links for network changes.

| Network | spark-01 | spark-02 | Ethernet device | RDMA device |
|---|---|---|---|---|
| Management | 10.0.0.96 | 10.0.0.22 | `enP7s7` | n/a |
| Primary rail (NFS + NCCL + bootstrap) | 192.168.100.1/24 | 192.168.100.2/24 | `enP2p1s0f0np0` | `roceP2p1s0f0` |
| Second rail (NCCL) | 192.168.101.1/24 | 192.168.101.2/24 | `enp1s0f0np0` | `rocep1s0f0` |

Device names are case-sensitive. Both rails use MTU 9000 and IPv4 RoCE v2 GID index 3 **on these
hosts**; confirm the GID index on your hardware rather than assuming it. No default gateway is
needed on either direct mesh subnet. Keep `spark-01-mesh` / `spark-02-mesh` on 192.168.100.x.

## 1. Inspect before changing anything

Run on the control machine with SSH to both nodes:

```bash
for node in spark-01 spark-02; do
  echo "===== $node ====="
  ssh "$node" '
    nvidia-smi
    ip -br -4 addr
    ip -4 route
    rdma link show
    show_gids
    nmcli -f NAME,TYPE,DEVICE connection show
    systemctl cat disable-unused-nics.service
    cat /usr/local/bin/disable-unused-nics.sh
  '
done
```

Stop serving with the control machine's existing cluster configuration before applying network
changes (`uv run spark-cluster down`, or use `-c <active-cluster-file>`). Finish active agent tasks
first. Keep management SSH and the primary NFS rail intact.

## 2. Persist the second rail

Inspect and back up the current host network configuration before editing. These are the
settings used on the two named nodes, not a universal provisioning script.

### spark-01 (Netplan / NetworkManager)

The head already had `/etc/netplan/91-disable-unused-interfaces.yaml` with
`enp1s0f0np0` configured for manual activation. Edit that interface's existing stanza (use
`sudo vi /etc/netplan/91-disable-unused-interfaces.yaml`); remove its
`activation-mode: manual` and preserve the other unused interface's stanza. The active
second-rail stanza should contain:

```yaml
network:
  version: 2
  ethernets:
    enp1s0f0np0:
      renderer: NetworkManager
      dhcp4: false
      dhcp6: false
      addresses: [192.168.101.1/24]
      mtu: 9000
      optional: true
```

This is a fragment showing only the relevant interface, not a replacement for the full existing
file. Check with `sudo netplan generate`; apply from a safe management session or local console
using `sudo netplan try`. Verify that the generated `netplan-enp1s0f0np0` profile autoconnects.

### spark-02 (NetworkManager)

On the worker the existing persistent profile for `enp1s0f0np0` was `Wired connection 4`.
Confirm its name and interface before modifying it; the temporary externally connected
profile is not the persistent profile.

```bash
nmcli -f connection.id,connection.interface-name,connection.autoconnect,ipv4.method,ipv4.addresses \
  connection show "Wired connection 4"
sudo nmcli connection modify "Wired connection 4" \
  ipv4.method manual ipv4.addresses 192.168.101.2/24 \
  ipv4.gateway "" ipv4.never-default yes ipv6.method disabled \
  802-3-ethernet.mtu 9000 connection.autoconnect yes
sudo nmcli connection up "Wired connection 4"
```

### Both nodes: stop the boot service from disabling the new rail

On both nodes the existing `disable-unused-nics.service` was still executing
`ip link set dev enp1s0f0np0 down` at boot. This overrode the persistent network profiles.
Edit `/usr/local/bin/disable-unused-nics.sh` with sudo/vi, removing **only** the line that
forces `enp1s0f0np0` down. Keep the two unused ports
`enp1s0f1np1` and `enP2p1s0f1np1` disabled. The service can remain enabled;
verify the script before restarting it:

```bash
cat /usr/local/bin/disable-unused-nics.sh
sudo systemctl restart disable-unused-nics.service
rdma link show
ip -br -4 addr
```

Both intended devices should report ACTIVE / LINK_UP. Check the persistent profiles
for MTU 9000 and autoconnect; ensure the original primary-rail address and route are unchanged.
Both sides should pass a jumbo-frame ping (example from spark-01):

```bash
ping -c 3 -I enP2p1s0f0np0 -M do -s 8972 192.168.100.2
ping -c 3 -I enp1s0f0np0 -M do -s 8972 192.168.101.2
show_gids
```

Repeat from spark-02 toward the .1 addresses. Verify index 3 is IPv4 v2 on each
active HCA on both hosts.

## 3. NFS lifecycle and reboot validation

Keep `/mnt/shared` on the original rail. See the [NFS host setup and read-ahead unit](../docker/README.md#host-setup)
for the mount options and the mount-bound `nfs-shared-readahead.service`.
With serving stopped, unmount on spark-02 (`sudo umount /mnt/shared`), reboot spark-01
and wait until its RDMA export is available, then reboot spark-02. Do not force a busy mount
to unmount; stop its users first.

After reboot, repeat the checks above and verify on spark-02:

```bash
findmnt -M /mnt/shared -t nfs,nfs4
systemctl is-active nfs-shared-readahead.service
cat /sys/class/bdi/$(mountpoint -d /mnt/shared)/read_ahead_kb
```

Expect `192.168.100.1:/mnt/shared`, `proto=rdma`, active service, 16384 KiB read-ahead.
If the mount failed because the head was unavailable, wait for the head, then
`sudo systemctl start mnt-shared.mount` and repeat the checks. Automatic recovery
from a worker-first boot remains deferred. Do not write into the unmounted directory.

## 4. Measure both physical rails concurrently

With inference stopped, on spark-01 run:

```bash
ib_write_bw -d rocep1s0f0 -x 3 -p 12000 -F --report_gbits -D 10 &
ib_write_bw -d roceP2p1s0f0 -x 3 -p 12001 -F --report_gbits -D 10 &
wait
```

In another terminal, on spark-02 run:

```bash
ib_write_bw -d rocep1s0f0 -x 3 -p 12000 -F --report_gbits -D 10 192.168.101.1 &
ib_write_bw -d roceP2p1s0f0 -x 3 -p 12001 -F --report_gbits -D 10 192.168.100.1 &
wait
```

Each command is a single-port 64 KiB RDMA write test; the concurrent aggregate
was approximately 98.02 + 98.02 = 196.04 Gb/s (24.5 GB/s decimal). This does not measure
GPU-to-GPU NCCL collective bandwidth or guarantee 2x inference speed.
If a port is already occupied, inspect `pgrep -a -x ib_write_bw` and stop only
stale benchmark processes before retrying. Do not benchmark during production inference.

## 5. Use the dual-rail serving configuration

`docker/cluster.yml` is the source of truth for container environment variables:

```yaml
NCCL_IB_HCA: "roceP2p1s0f0,rocep1s0f0"
NCCL_IB_GID_INDEX: 3
NCCL_SOCKET_IFNAME: enP2p1s0f0np0
NCCL_NET_GDR_LEVEL: 0
NCCL_IB_GDR_DMABUF_ENABLE: 0
NCCL_CROSS_NIC: 0
```

Keep the existing head-only `NCCL_NET_PLUGIN: none` and other stability/QoS settings.
GPUDirect remains disabled because the previous GB10 configuration hung with DMABUF.
A shell profile or MPI test setting is not the serving configuration.

From the control machine, with all repositories at the same clean commit:

```bash
uv run spark-cluster check
uv run spark-cluster sync --dry-run
uv run spark-cluster up --timeout 45
ssh spark-01 'docker logs vllm-server 2>&1 | grep -F "NET/IB : Using" | sort -u'
ssh spark-02 'docker logs vllm-worker 2>&1 | grep -F "NET/IB : Using" | sort -u'
```

Both logs should list both HCA names with RoCE; the OOB interface should remain
`enP2p1s0f0np0` on 192.168.100.x. Device detection is not itself proof of how
much collective traffic uses each rail. For single-rail fallback, use a copy of
the cluster YAML with `NCCL_IB_HCA: roceP2p1s0f0` and a verified GID index
(the original baseline used 0; the updated IPv4 RoCE v2 configuration uses 3).
Keep the rest unchanged and restart using `-c`. See the performance baseline for full rollback.

## Optional standalone NCCL/MPI diagnostics (historical)

These older host-installed MPI/NCCL diagnostics are not required for MixVLLM serving or the dual-rail raw RDMA test. They were not rerun in December; use versions appropriate to your host OS and CUDA installation. Do not replace the container's NCCL or driver to run this guide. Run on **both nodes**:

### Install Build Tools and MPI

```bash
sudo apt update
sudo apt install -y git build-essential openmpi-bin libopenmpi-dev

# Verify MPI installation
which mpirun
mpirun --version
```

### Install NCCL

```bash
# Add NVIDIA repository (if not already added)
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/sbsa/cuda-keyring_1.0-1_all.deb
sudo dpkg -i cuda-keyring_1.0-1_all.deb

# Install NCCL
sudo apt update
sudo apt install -y libnccl2 libnccl-dev

# Verify NCCL installation
ls /usr/include/nccl.h
```

### Optional host tuning (historical)

Run on **both nodes**:

### Step 1: Configure Network Buffers

```bash
# Set network buffer sizes
sudo sysctl -w net.core.rmem_max=268435456
sudo sysctl -w net.core.wmem_max=268435456

# Make permanent
echo "net.core.rmem_max=268435456" | sudo tee /etc/sysctl.d/90-rdma-tuning.conf
echo "net.core.wmem_max=268435456" | sudo tee -a /etc/sysctl.d/90-rdma-tuning.conf
```

### Step 2: Configure Memory Limits

```bash
# Check current limit
ulimit -l

# Set unlimited memlock
echo -e "* soft memlock unlimited\n* hard memlock unlimited" | sudo tee -a /etc/security/limits.conf

# Note: Logout/login required for this to take effect
```

### Step 3: Set MTU to 9000

```bash
# Set MTU on RDMA interfaces (adjust interface names as needed)
sudo ip link set dev enP2p1s0f0np0 mtu 9000
sudo ip link set dev enp1s0f0np0 mtu 9000

# Verify
ip link show enP2p1s0f0np0 | grep mtu
```

### Building NCCL Tests

Use a fresh working directory on **both nodes** (avoid overwriting an existing build):

```bash
cd "$(mktemp -d)"

# Clone NCCL tests
git clone https://github.com/NVIDIA/nccl-tests.git
cd nccl-tests

# Build with MPI support
make MPI=1 MPI_HOME=/usr CUDA_HOME=/usr/local/cuda CC=mpicc CXX=mpicxx

# Install
sudo mkdir -p /usr/local/nccl-tests
sudo cp -r build/* /usr/local/nccl-tests/

# Verify
ls /usr/local/nccl-tests/ | grep all_reduce
/usr/local/nccl-tests/all_reduce_perf --help | head -5
```

### Testing Inter-Node Communication

#### Setup Passwordless SSH

On spark-01 (main hostname):

```bash
# Generate SSH key if needed
ssh-keygen -t ed25519

# Copy to spark-02-mesh (using mesh network IP)
ssh-copy-id geo@192.168.100.2

# Test
ssh geo@192.168.100.2 hostname
```

Repeat from spark-02 to spark-01-mesh:
```bash
ssh-copy-id geo@192.168.100.1
ssh geo@192.168.100.1 hostname
```

Add to ~/.ssh/config for convenience:
```bash
Host spark-01-mesh
    Hostname 192.168.100.1
    User geo

Host spark-02-mesh
    Hostname 192.168.100.2
    User geo
```

#### Run NCCL Performance Test

From spark-01 (using the mesh network):

```bash
# Set environment to avoid X11 issues
export DISPLAY=""

# Run inter-node all-reduce test using IP addresses
mpirun -np 2 -H 192.168.100.1,192.168.100.2 \
  --mca btl_tcp_if_include enP2p1s0f0np0 \
  --mca oob_tcp_if_include enP2p1s0f0np0 \
  -x DISPLAY="" \
  -x NCCL_DEBUG=INFO \
  -x NCCL_IB_HCA=roceP2p1s0f0,rocep1s0f0 \
  -x NCCL_IB_GID_INDEX=3 \
  -x NCCL_SOCKET_IFNAME=enP2p1s0f0np0 \
  -x NCCL_NET_GDR_LEVEL=0 \
  -x NCCL_IB_GDR_DMABUF_ENABLE=0 \
  -x NCCL_CROSS_NIC=0 \
  /usr/local/nccl-tests/all_reduce_perf -b 8 -e 512M -f 2 -g 1
```

Note: Using IP addresses (192.168.100.1, 192.168.100.2) is more reliable than hostnames for MPI.

Expected results:
- Check that both intended HCAs appear in NET/IB and that there is no TCP fallback.
- The old single-rail run measured about 12 GB/s on large all-reduces; dual-rail NCCL collective bandwidth was not measured in the December experiment.

## References

- [NCCL documentation](https://docs.nvidia.com/deeplearning/nccl/)
- [NCCL Tests repository](https://github.com/NVIDIA/nccl-tests)
