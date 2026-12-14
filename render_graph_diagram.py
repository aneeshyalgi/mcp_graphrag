"""Render the graph schema (graph_store.py) as an image, without loading the app or a model.

Usage:
    python render_graph_diagram.py
    python render_graph_diagram.py --output graph_structure.svg

Requires the Graphviz system package (the ``dot`` executable), not a Python
Graphviz package. On Debian/Ubuntu: apt-get install graphviz
"""

import argparse
from pathlib import Path
import shutil
import subprocess


DIAGRAM = r"""
digraph GraphRAG {
    graph [
        rankdir=LR,
        bgcolor="white",
        pad=0.45,
        nodesep=0.45,
        ranksep=1.15,
        splines=spline,
        dpi=160,
        fontname="DejaVu Sans,Segoe UI",
        fontsize=24,
        fontcolor="#172B40",
        labelloc=t,
        label="Knowledge graph in LadybugDB\n ",
        newrank=true
    ];
    node [
        shape=box,
        style="rounded,filled",
        fontname="DejaVu Sans,Segoe UI",
        fontsize=14,
        fontcolor="#172B40",
        color="#9AB9D2",
        fillcolor="#EDF5FC",
        penwidth=1.4,
        margin="0.22,0.16"
    ];
    edge [
        fontname="DejaVu Sans,Segoe UI",
        fontsize=11,
        color="#44769E",
        fontcolor="#315C7F",
        penwidth=1.5,
        arrowsize=0.8
    ];

    page [
        fillcolor="#183E5A",
        color="#183E5A",
        fontcolor="white",
        label=<<B>Page</B><BR/><FONT POINT-SIZE="11">A help page: URL, title,<BR/>text and embedding</FONT>>
    ];

    subgraph cluster_structure {
        label="STRUCTURE + LINKS\nRead from the page";
        fontsize=13;
        fontcolor="#315C7F";
        color="#D8E5EF";
        style="rounded,filled";
        fillcolor="#FAFCFE";
        margin=22;

        section [label=<<B>Section: product</B><BR/><FONT POINT-SIZE="11">The product the title names</FONT>>];
        anchor [label=<<B>Section: heading</B><BR/><FONT POINT-SIZE="11">A heading with its own #address</FONT>>];
        other_page [label=<<B>Another page</B><BR/><FONT POINT-SIZE="11">Link target is in the corpus</FONT>>];
        resource [label=<<B>Resource</B><BR/><FONT POINT-SIZE="11">Link target is not in the corpus</FONT>>];

        { rank=same; section; anchor; other_page; resource; }
        section -> anchor -> other_page -> resource [style=invis];
    }

    subgraph cluster_knowledge {
        label="KNOWLEDGE\nFacts from the page text, names linked to entities";
        fontsize=13;
        fontcolor="#67518F";
        color="#E2DAEF";
        style="rounded,filled";
        fillcolor="#FCFAFE";
        margin=22;

        entity [
            color="#AA96C8", fillcolor="#F1EBF8",
            label=<<B>Entity</B><BR/><FONT POINT-SIZE="11">Name, type, other names,<BR/>embedding</FONT>>
        ];
        other_entity [
            color="#AA96C8", fillcolor="#F1EBF8",
            label=<<B>Another entity</B><BR/><FONT POINT-SIZE="11">Product, feature, plan, task ...</FONT>>
        ];
        entity -> other_entity [
            label="FACT\nrelation, quote, page",
            color="#8063A8", fontcolor="#67518F"
        ];
    }

    page -> section [label="IN_SECTION"];
    page -> anchor [label="HAS_SECTION"];
    page -> other_page [label="LINKS_TO"];
    page -> resource [label="LINKS_TO"];
    page -> entity [
        label="MENTIONS\nname on the page, score", color="#8063A8", fontcolor="#67518F"
    ];
}
"""


def render_diagram(output: Path) -> Path:
    """Use Graphviz to lay out nodes, route arrows, and render PNG or SVG."""
    image_format = output.suffix.lower().lstrip(".")
    if image_format not in {"png", "svg"}:
        raise ValueError("Output must have a .png or .svg extension.")

    dot = shutil.which("dot")
    if dot is None:
        raise RuntimeError(
            "Graphviz is not installed. Install its 'dot' executable "
            "(Debian/Ubuntu: apt-get install graphviz), then run this script again."
        )

    result = subprocess.run(
        [dot, f"-T{image_format}"],
        input=DIAGRAM.encode("utf-8"),
        stdout=subprocess.PIPE,
        check=True,
        timeout=30,
    )
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(result.stdout)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("graph_structure.png"),
        help="Output .png or .svg path (default: graph_structure.png beside this script).",
    )
    args = parser.parse_args()
    try:
        output = render_diagram(args.output)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Diagram saved to {output}")


if __name__ == "__main__":
    main()
