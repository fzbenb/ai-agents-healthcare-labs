"""Lab 5 Task 6: the read-only FHIR tools behind an MCP server (stdio).

Start it with:  python -m labkit.fhir_mcp_server
It exposes two READ-ONLY tools, get_observations and lookup_loinc, backed by the same functions as
labkit.fhirlab.make_fhir_tools. There is no write tool: least privilege.
"""

from __future__ import annotations

try:   # mcp 2.x
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:   # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

from labkit import DATA_DIR, fhirlab

_TOOLS = fhirlab.make_fhir_tools(fhirlab.load(DATA_DIR / "lab05"))
server = _Server("fhir-readonly")


@server.tool()
def get_observations(patient_id: str) -> dict:
    """List a patient's laboratory Observations (FHIR): id, LOINC code, test name, value, unit, request.
    patient_id is like 'pat-01'."""
    return _TOOLS["get_observations"](patient_id)


@server.tool()
def lookup_loinc(code: str) -> dict:
    """Look up a LOINC code in the laboratory's LOINC table: name and expected unit."""
    return _TOOLS["lookup_loinc"](code)


if __name__ == "__main__":
    server.run()
