"""Infrastructure NLP task definitions for benchmarking."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskSample:
    """A single benchmark sample."""
    input_text: str
    expected: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkTask:
    """A benchmark task with samples."""
    name: str
    description: str
    metric: str  # accuracy, f1, exact_match, bleu
    category: str  # parsing, classification, extraction, generation, qa
    samples: list[TaskSample] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.samples)


def _config_parsing_task() -> BenchmarkTask:
    samples = [
        TaskSample(
            input_text=(
                "hostname core-rtr-nyc-01\n!\ninterface GigabitEthernet0/0\n"
                " ip address 10.0.0.1 255.255.255.0\n no shutdown\n!\n"
                "interface GigabitEthernet0/1\n ip address 10.0.1.1 255.255.255.0"
            ),
            expected=(
                "hostname: core-rtr-nyc-01, interfaces: "
                "GigabitEthernet0/0 (10.0.0.1/24), GigabitEthernet0/1 (10.0.1.1/24)"
            ),
        ),
        TaskSample(
            input_text=(
                "set system host-name edge-fw-lax-02\n"
                "set interfaces ge-0/0/0 unit 0 family inet address 172.16.0.1/30"
            ),
            expected="hostname: edge-fw-lax-02, interfaces: ge-0/0/0 (172.16.0.1/30)",
        ),
        TaskSample(
            input_text=(
                "hostname spine-01\n!\ninterface Loopback0\n"
                " ip address 10.255.0.1 255.255.255.255\n!\n"
                "router bgp 65000\n bgp router-id 10.255.0.1"
            ),
            expected=(
                "hostname: spine-01, interfaces: Loopback0 (10.255.0.1/32), bgp_asn: 65000"
            ),
        ),
        TaskSample(
            input_text=(
                "hostname access-sw-chi-03\n!\nvlan 100\n name GUEST\n!\nvlan 200\n name CORPORATE"
            ),
            expected="hostname: access-sw-chi-03, vlans: 100 (GUEST), 200 (CORPORATE)",
        ),
        TaskSample(
            input_text=(
                "set system host-name dist-rtr-01\n"
                "set protocols ospf area 0.0.0.0 interface ge-0/0/0\n"
                "set protocols ospf area 0.0.0.0 interface lo0.0 passive"
            ),
            expected=(
                "hostname: dist-rtr-01, ospf_area: 0.0.0.0, "
                "interfaces: ge-0/0/0, lo0.0 (passive)"
            ),
        ),
    ]
    return BenchmarkTask(
        name="config_parsing",
        description="Extract structured information from network device configurations",
        metric="exact_match",
        category="parsing",
        samples=samples,
        tags=["cisco", "junos", "parsing"],
    )


def _log_classification_task() -> BenchmarkTask:
    samples = [
        TaskSample(
            input_text=(
                "Feb 22 10:15:33 core-rtr-01 %LINEPROTO-5-UPDOWN: "
                "Line protocol on Interface GigabitEthernet0/1, changed state to down"
            ),
            expected="interface_down",
        ),
        TaskSample(
            input_text=(
                "Feb 22 10:16:01 fw-01 %ASA-4-106023: "
                "Deny tcp src outside:203.0.113.5/44521 dst inside:10.0.0.50/22"
            ),
            expected="security_deny",
        ),
        TaskSample(
            input_text=(
                "Feb 22 10:17:45 sw-access-01 %LINK-3-UPDOWN: "
                "Interface FastEthernet0/24, changed state to up"
            ),
            expected="interface_up",
        ),
        TaskSample(
            input_text="Feb 22 10:20:00 core-rtr-01 %BGP-5-ADJCHANGE: neighbor 10.0.0.2 Up",
            expected="bgp_neighbor_up",
        ),
        TaskSample(
            input_text=(
                "Feb 22 10:21:33 core-rtr-01 %BGP-3-ADJCHANGE: "
                "neighbor 10.0.0.3 Down BGP Notification sent"
            ),
            expected="bgp_neighbor_down",
        ),
        TaskSample(
            input_text=(
                "Feb 22 10:22:00 sw-01 %SPANTREE-2-BLOCK_INCONSISTENT: "
                "Block inconsistent on port FastEthernet0/12"
            ),
            expected="stp_issue",
        ),
        TaskSample(
            input_text=(
                "Feb 22 10:23:15 rtr-01 %OSPF-5-ADJCHG: "
                "Process 1, Nbr 2.2.2.2 on GigabitEthernet0/0 from FULL to DOWN"
            ),
            expected="ospf_neighbor_down",
        ),
        TaskSample(
            input_text=(
                "Feb 22 10:24:00 fw-01 %ASA-6-302013: "
                "Built inbound TCP connection for outside:198.51.100.10/443"
            ),
            expected="connection_built",
        ),
        TaskSample(
            input_text="Feb 22 10:25:30 sw-01 %ETHPORT-5-IF_UP: Interface Ethernet1/1 is up",
            expected="interface_up",
        ),
        TaskSample(
            input_text=(
                "Feb 22 10:26:00 rtr-edge-01 %SYS-5-CONFIG_I: "
                "Configured from console by admin on vty0"
            ),
            expected="config_change",
        ),
    ]
    return BenchmarkTask(
        name="log_classification",
        description="Classify network syslog messages by event type",
        metric="accuracy",
        category="classification",
        samples=samples,
        tags=["syslog", "classification"],
    )


def _cve_extraction_task() -> BenchmarkTask:
    samples = [
        TaskSample(
            input_text=(
                "A critical vulnerability CVE-2024-3400 in Palo Alto PAN-OS allows "
                "unauthenticated remote code execution via the GlobalProtect gateway."
            ),
            expected="CVE-2024-3400",
        ),
        TaskSample(
            input_text=(
                "Cisco has patched CVE-2024-20353 and CVE-2024-20359 in ASA and FTD software. "
                "Both are actively exploited."
            ),
            expected="CVE-2024-20353, CVE-2024-20359",
        ),
        TaskSample(
            input_text=(
                "The Juniper SRX vulnerability (CVE-2024-21591) allows pre-auth RCE "
                "through the J-Web interface."
            ),
            expected="CVE-2024-21591",
        ),
        TaskSample(
            input_text=(
                "Multiple Fortinet FortiOS flaws including CVE-2024-21762, CVE-2024-23113, "
                "and CVE-2024-23108 affect SSL VPN."
            ),
            expected="CVE-2024-21762, CVE-2024-23113, CVE-2024-23108",
        ),
        TaskSample(
            input_text=(
                "This advisory covers general hardening recommendations. "
                "No specific CVEs are referenced."
            ),
            expected="NONE",
        ),
    ]
    return BenchmarkTask(
        name="cve_extraction",
        description="Extract CVE identifiers from security advisory text",
        metric="exact_match",
        category="extraction",
        samples=samples,
        tags=["cve", "security", "extraction"],
    )


def _troubleshooting_qa_task() -> BenchmarkTask:
    samples = [
        TaskSample(
            input_text=(
                "BGP neighbor 10.0.0.2 is stuck in Active state. "
                "What are the most likely causes?"
            ),
            expected=(
                "TCP connection failure (port 179 blocked by ACL/firewall), "
                "incorrect neighbor IP, AS number mismatch, "
                "missing ebgp-multihop for non-directly-connected peers"
            ),
        ),
        TaskSample(
            input_text=(
                "OSPF neighbor adjacency won't form between two routers on the same subnet. "
                "What should I check?"
            ),
            expected=(
                "Area ID mismatch, hello/dead timer mismatch, authentication mismatch, "
                "MTU mismatch, network type mismatch, passive interface"
            ),
        ),
        TaskSample(
            input_text=(
                "Interface GigabitEthernet0/0 shows 'up/down' status. "
                "What does this indicate?"
            ),
            expected=(
                "Layer 1 (physical) is up but Layer 2 (data link/protocol) is down. "
                "Common causes: encapsulation mismatch, keepalive failure, "
                "clock rate missing on serial, speed/duplex mismatch"
            ),
        ),
        TaskSample(
            input_text=(
                "Users report intermittent connectivity. The switch shows increasing CRC errors "
                "on an interface. What's the likely cause?"
            ),
            expected=(
                "Physical layer issue: bad cable, damaged SFP/transceiver, "
                "EMI interference, cable length exceeded, dirty fiber connector"
            ),
        ),
        TaskSample(
            input_text=(
                "After adding a new VLAN, traffic isn't flowing between sites. "
                "What should I verify?"
            ),
            expected=(
                "VLAN allowed on trunk links between switches, "
                "VLAN exists on all switches in path, "
                "SVI/routed interface configured for inter-VLAN routing, "
                "spanning-tree not blocking the VLAN"
            ),
        ),
    ]
    return BenchmarkTask(
        name="troubleshooting_qa",
        description="Answer network troubleshooting questions",
        metric="bleu",
        category="qa",
        samples=samples,
        tags=["troubleshooting", "qa"],
    )


def _command_generation_task() -> BenchmarkTask:
    samples = [
        TaskSample(
            input_text="Configure OSPF process 1 on interface GigabitEthernet0/0 in area 0",
            expected="router ospf 1\n network <interface-ip> 0.0.0.0 area 0",
        ),
        TaskSample(
            input_text=(
                "Create an access list to permit SSH from 10.0.0.0/24 to any destination"
            ),
            expected=(
                "ip access-list extended PERMIT-SSH\n permit tcp 10.0.0.0 0.0.0.255 any eq 22"
            ),
        ),
        TaskSample(
            input_text="Set the hostname to core-rtr-01 and configure the banner MOTD",
            expected="hostname core-rtr-01\nbanner motd # Authorized Access Only #",
        ),
        TaskSample(
            input_text="Configure BGP with AS 65000 and add neighbor 10.0.0.2 in AS 65001",
            expected="router bgp 65000\n neighbor 10.0.0.2 remote-as 65001",
        ),
        TaskSample(
            input_text="Enable SSH version 2 and disable telnet on VTY lines",
            expected="ip ssh version 2\nline vty 0 15\n transport input ssh",
        ),
    ]
    return BenchmarkTask(
        name="command_generation",
        description="Generate network CLI commands from natural language descriptions",
        metric="bleu",
        category="generation",
        samples=samples,
        tags=["generation", "cli"],
    )


# Task registry
TASKS: dict[str, BenchmarkTask] = {}


def _init_tasks() -> None:
    for factory in [
        _config_parsing_task,
        _log_classification_task,
        _cve_extraction_task,
        _troubleshooting_qa_task,
        _command_generation_task,
    ]:
        task = factory()
        TASKS[task.name] = task


_init_tasks()


def get_task(name: str) -> BenchmarkTask | None:
    return TASKS.get(name)


def list_tasks(category: str | None = None) -> list[BenchmarkTask]:
    tasks = list(TASKS.values())
    if category:
        tasks = [t for t in tasks if t.category == category]
    return tasks
