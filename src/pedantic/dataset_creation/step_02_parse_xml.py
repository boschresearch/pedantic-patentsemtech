from collections import defaultdict
import json
import re
from pathlib import Path

import nltk
import rich.syntax
from hydralette import Config, Field
from lxml import etree
from pyrootutils import setup_root
from tqdm import tqdm

from pedantic.utils import get_logger, redirect_stdout_stderr


root = setup_root(__file__)
logger = get_logger()
rich_console = rich.console.Console()


cfg = Config(
    out_dir=Field(default=root / "data" / "output" / "applications", type=Path),
    claims=True,
    spec=True,
    rejection=True,
)

default_namespaces = {
    "uspat": "urn:us:gov:doc:uspto:patent",
    "com": "http://www.wipo.int/standards/XMLSchema/ST96/Common",
    "pat": "http://www.wipo.int/standards/XMLSchema/ST96/Patent",
    "uscom": "urn:us:gov:doc:uspto:common",
    "xsi": "http://www.w3.org/2001/XMLSchema-instance",
}


def get_all_text(
    element: etree._Element,
    namespaces: dict,
    ignoretags: set[str] = {
        "com:Del",
        "uspat:ClaimText",
        "boundary-data",
        "pat:BoundaryData",
        "com:Image",
    },
):
    ignoretags = ignoretags | {
        f"{{{long_ns}}}{ignoretag[ignoretag.index(':')+1:]}"
        if ignoretag.startswith(short_ns + ":")
        else ignoretag
        for ignoretag in ignoretags
        for short_ns, long_ns in namespaces.items()
    }

    text = element.text or ""
    for child in element:  # type: ignore
        if child.tag not in ignoretags:
            child: etree._Element
            text += get_all_text(child, namespaces=namespaces, ignoretags=ignoretags)
        text += child.tail or ""
    return text


class ClaimsParser:
    @staticmethod
    def clean_feature(feature: str) -> str:
        feature = re.sub(r"(\s*\d+\.?\s*)(\((.*)\))", r"\1", feature, re.I)
        feature = re.sub(r"\s+", " ", feature)
        feature = re.sub(
            r"Application\s*Serial\s*No.*Docket No.*Response\s*to\s*.*Office Action",
            "",
            feature,
            re.DOTALL,
        )
        return feature.strip()

    @staticmethod
    def parse_refs(s: str) -> list[int]:
        return [int(r) for r in re.findall(r"CLM-(\d+)", s)]

    @staticmethod
    def format_claim(features: list[str]) -> str:
        s = ""
        for feature in features:
            feature = re.sub(r"([:;](?:\s*and\s*)?)", r"\1\n\t", feature)
            if not re.search(r"\s$", feature):
                feature += " "
            s += feature
        return s

    @staticmethod
    def parse_xml(f: Path) -> tuple[dict, str]:
        xml_str = f.read_bytes()
        parser = etree.XMLParser(remove_pis=True)
        tree: etree._Element = etree.fromstring(xml_str, parser)
        namespaces = default_namespaces | {k: v for k, v in tree.nsmap.items() if k is not None}

        claims = {}
        claim_elems: list[etree._Element] = tree.xpath(
            "//uspat:Claim", namespaces=namespaces
        ) or tree.xpath("//claim")
        for claim_elem in claim_elems:
            if any(
                key.endswith("id") and value.startswith("UNKNOWN")
                for key, value in claim_elem.attrib.items()
            ):
                continue

            feature_elems = [
                *claim_elem.xpath(".//uspat:ClaimText", namespaces=namespaces),
                *claim_elem.xpath(".//claim-text", namespaces=namespaces),
            ]
            features = [
                ClaimsParser.clean_feature(get_all_text(feature, namespaces=namespaces))
                for feature in feature_elems
            ]
            features = [feature for feature in features if feature]

            if features and (number_re := re.findall(r"^(\d+)\s*\.", features[0])):
                number = int(number_re[0])
            elif number_elems := claim_elem.xpath(".//pat:ClaimNumber", namespaces=namespaces):
                number = int(number_elems[0].text)
            else:
                number = max(claims.keys()) + 1 if claims else 1

            if not features:
                features = [f"{number}. (Canceled)"]

            claim_text = ClaimsParser.format_claim(features)

            canceled = len(features) == 1 and bool(re.match(r"\d+\.\s+\(Canceled\)", features[0]))

            parent_elems: list[etree._Element] = claim_elem.xpath(
                ".//uspat:ClaimReference", namespaces=namespaces
            ) + claim_elem.xpath(".//pat:ClaimReference", namespaces=namespaces)
            parent_claim_nums = list(
                set(
                    n
                    for p in parent_elems
                    for n in ClaimsParser.parse_refs(
                        p.get(f"{{{namespaces['com']}}}idrefs", default="")
                    )
                )
            )
            if not parent_claim_nums:
                parent_claim_nums = [int(i) for i in re.findall(r"claim\s(\d+)", claim_text)]

            independent = not parent_claim_nums and not any(
                re.search(r"claim \d+", feature, re.I) for feature in features
            )

            assert number not in claims, "Claims document contains duplicate claims"

            claims[number] = dict(
                number=number,
                text=claim_text,
                parents=parent_claim_nums,
                independent=independent,
                canceled=canceled,
            )

        assert set(claims.keys()) == set(range(1, len(claims) + 1)), "Non-continuous claim numbers"
        assert all(
            c["text"].startswith(str(c["number"])) for c in claims.values()
        ), "Invalid claim start"
        assert all(
            parent in claims for c in claims.values() for parent in c["parents"]
        ), "Parent doesnt exist"
        claims_md = "\n\n".join(c["text"] for c in claims.values())
        return claims, claims_md


class SpecParser:
    @staticmethod
    def merge_paragraphs(ps: list[str]) -> list[str]:
        ps_ = []
        for p in ps:
            if not ps_ or re.match(r"^\[\d\d\d\d\]", p):
                ps_.append(p)
            else:
                ps_[-1] = ps_[-1] + " " + p
        return ps_

    @staticmethod
    def parse_xml(f: Path) -> tuple[dict, str]:
        xml_str = f.read_bytes()
        parser = etree.XMLParser(remove_pis=True)
        tree: etree._Element = etree.fromstring(xml_str, parser)
        namespaces = default_namespaces | {k: v for k, v in tree.nsmap.items() if k is not None}

        current_heading = None
        current_section = []
        sections = []

        spec_nodes = tree.xpath("./pat:Specification", namespaces=namespaces) or tree.xpath(
            "./description", namespaces=namespaces
        )
        if spec_nodes:
            tree = spec_nodes[0]

        paragraphs = (
            tree.xpath("./*[self::uscom:P or self::uscom:Heading]", namespaces=namespaces)
            or tree.xpath("./*[self::pat:P or self::pat:Heading]", namespaces=namespaces)
            or tree.xpath("./p | ./heading", namespaces=namespaces)
        )
        assert paragraphs, "No paragraphs found"

        for element in paragraphs:
            element: etree._Element

            if "heading" in element.tag.lower():
                section_heading = get_all_text(element, namespaces=namespaces)
                if current_heading is not None:
                    sections.append((current_heading, current_section))
                current_heading = section_heading
                current_section = []
                continue

            if current_heading is not None:
                p_text = RejectionParser.clean_paragraph(
                    get_all_text(element, namespaces=namespaces)
                )
                sep = "<----paragraph-separator---->"
                for p in re.sub(r"(\[\d\d\d\d\])", rf"{sep}\1", p_text).split(sep):
                    p = p.strip()
                    if len(p) > 5_000:
                        ps = split_text_by_sentences(p, 5_000)
                    else:
                        ps = [p]
                    for p in ps:
                        if p:
                            current_section.append(p.strip())

        if current_section:
            sections.append((current_heading, current_section))

        sections_dict: dict[str, list[str]] = {
            heading: [p for p in SpecParser.merge_paragraphs(paragraphs) if p.strip()]
            for heading, paragraphs in sections
        }
        sections_md = RejectionParser.format_md(sections_dict)

        return sections_dict, sections_md


def split_text_by_sentences(text, threshold):
    sentences = nltk.sent_tokenize(text)
    segments = []
    current_segment = ""

    for sentence in sentences:
        if len(current_segment) + len(sentence) > threshold:
            if current_segment:
                segments.append(current_segment.strip())
            current_segment = sentence
        else:
            current_segment += " " + sentence if current_segment else sentence

    if current_segment:
        segments.append(current_segment.strip())

    return segments


class RejectionParser:
    @staticmethod
    def clean_paragraph(p: str) -> str:
        p = p.strip()
        p = re.sub(r"[ \t]+", " ", p)
        p = re.sub(r"\n{2,}", "\n\n", p)
        p = re.sub(r"[\"'“”‘’„❝❞]", "'", p)
        p = re.sub(r"…", "...", p)
        return p

    @staticmethod
    def format_md(sections: dict[str, list[str]]) -> str:
        s = ""
        for heading, paras in sections.items():
            s += f"# {heading}\n\n"
            for para in paras:
                s += para
                s += "\n\n"
        return s.strip()

    @staticmethod
    def is_section_heading(heading: str) -> bool:
        heading_patterns = (
            r"Conclusion",
            r"Claims? Rejections?.*",
            r"Information Disclosure Statement",
            r"Claims? Objections?",
            r"Allowable Subject Matter",
            r"Drawings",
            r"Specification",
            r"Priority",
            r"Claim Interpretation",
            r"Double Patenting",
            r"Status of Claims",
            r"Introduction",
            r"Examiner Notes?",
            r"Notice of Pre-AIA or AIA Status",
            r"Claim Interpretation.*",
            r"Response to Arguments",
        )
        return any(re.match(rf"^{pattern}$", heading, re.I) for pattern in heading_patterns)

    @staticmethod
    def parse_xml(f: Path) -> tuple[dict, str]:
        xml_str = f.read_bytes()
        parser = etree.XMLParser(remove_pis=True)
        tree: etree._Element = etree.fromstring(xml_str, parser)
        namespaces = default_namespaces | {k: v for k, v in tree.nsmap.items() if k is not None}

        current_heading = None
        current_section = []
        sections = []
        for element in tree.xpath(
            "./*[self::uscom:P or self::uscom:FormParagraph]", namespaces=namespaces
        ):
            element: etree._Element

            # check for section heading
            section_heading_ = element.xpath(".//com:B/com:I", namespaces=namespaces)
            if section_heading_:
                section_heading = section_heading_[0].text
                if section_heading and RejectionParser.is_section_heading(section_heading):
                    if current_heading is not None:
                        sections.append((current_heading, current_section))
                    current_heading = section_heading
                    current_section = []
                    continue

            # add full text paragraphs to section
            if current_heading is not None:
                if element.tag == f"{{{namespaces['uscom']}}}P":
                    current_section.append(
                        RejectionParser.clean_paragraph(
                            get_all_text(element, namespaces=namespaces)
                        )
                    )
                elif element.tag == f"{{{namespaces['uscom']}}}FormParagraph":
                    for p in element.xpath("./uscom:P", namespaces=namespaces):
                        current_section.append(
                            RejectionParser.clean_paragraph(get_all_text(p, namespaces=namespaces))
                        )

        if current_section:
            sections.append((current_heading, current_section))

        sections_dict: dict[str, list[str]] = {
            heading: [p for p in paragraphs if p.strip()] for heading, paragraphs in sections
        }
        sections_md = RejectionParser.format_md(sections_dict)

        return sections_dict, sections_md


def main(cfg: Config):
    rich_console.print(rich.syntax.Syntax(cfg.to_yaml(), "yaml"))
    out_dir: Path = cfg.out_dir
    do_parse_claims: bool = cfg.claims
    do_parse_spec: bool = cfg.spec
    do_parse_rejection: bool = cfg.rejection

    sample_dirs = list(out_dir.glob("*/*/"))

    with tqdm(sample_dirs) as pbar:
        stats = defaultdict(int)
        for sample_dir in pbar:
            pbar.set_postfix(stats)
            failed = False

            if do_parse_claims:
                try:
                    claims_dict, claims_md = ClaimsParser.parse_xml(sample_dir / "claims.xml")
                    assert claims_md.strip(), "Empty claims"
                    sample_dir.joinpath("claims.json").write_text(json.dumps(claims_dict, indent=4))
                    sample_dir.joinpath("claims.md").write_text(claims_md)
                except KeyboardInterrupt:
                    break
                except Exception as e:  # noqa
                    # logger.warning(f"\n{sample_dir.parent.name}: Exception parsing claims: {repr(e)}")
                    stats["failed_cl"] += 1
                    failed = True

            if do_parse_spec:
                try:
                    spec_dict, spec_md = SpecParser.parse_xml(sample_dir / "specification.xml")
                    assert spec_md.strip(), "Empty spec"
                    sample_dir.joinpath("specification.json").write_text(
                        json.dumps(spec_dict, indent=4)
                    )
                    sample_dir.joinpath("specification.md").write_text(spec_md)
                except KeyboardInterrupt:
                    break
                except Exception as e:  # noqa
                    # logger.warning(f"\n{sample_dir.parent.name}: Exception parsing spec: {repr(e)}")
                    stats["failed_spec"] += 1
                    failed = True

            if do_parse_rejection:
                try:
                    rej_dict, rej_md = RejectionParser.parse_xml(sample_dir / "rejection.xml")
                    assert rej_md.strip(), "Empty rejection"
                    sample_dir.joinpath("rejection.json").write_text(json.dumps(rej_dict, indent=4))
                    sample_dir.joinpath("rejection.md").write_text(rej_md)
                except KeyboardInterrupt:
                    break
                except Exception as e:  # noqa
                    # logger.warning(f"\n{sample_dir.parent.name}: Exception parsing rejection: {repr(e)}")
                    stats["failed_rej"] += 1
                    failed = True

            stats["failed"] += int(failed)


if __name__ == "__main__":
    cfg.apply()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    with (
        root.joinpath("data/output/output_step_02.log").open("w") as log_f,
        redirect_stdout_stderr(log_f),
    ):
        main(cfg)
