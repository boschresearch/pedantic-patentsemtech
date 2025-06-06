import re
import typing

if typing.TYPE_CHECKING:
    from pedantic.dataset.dataset import PEDANTICDataset


def main_dataset_table(ds: "PEDANTICDataset") -> str:
    tex_template = r"""
\begin{tabular}{cccccc}
    \toprule
                                  &                                 & \multicolumn{4}{c}{Dataset Splits}                                                                                                                       \\
    \cmidrule(lr){3-6}
                                  &                                 & All                                 & Train                                 & Test                                 & Validation                          \\
    \midrule
    \multirow{5}{*}{Claims}       & Total                           & cl--total--all                      & cl--total--train                      & cl--total--test                      & cl--total--val                      \\
    \cmidrule(lr){2-6}
                                  & Definite                        & cl--def--all                        & cl--def--train                        & cl--def--test                        & cl--def--val                        \\
                                  & Indefinite                      & cl--indef--all                      & cl--indef--train                      & cl--indef--test                      & cl--indef--val                      \\
    \cmidrule(lr){2-6}
                                  & Independent                     & cl--ind--all                        & cl--ind--train                        & cl--ind--test                        & cl--ind--val                        \\
                                  & Dependent                       & cl--dep--all                        & cl--dep--train                        & cl--dep--test                        & cl--dep--val                        \\
    \midrule
    \multirow{3}{*}{Applications} & Total                           & appl--total--all                    & appl--total--train                    & appl--total--test                    & appl--total--val                    \\
    \cmidrule(lr){2-6}
                                  & Definite                        & appl--def--all                      & appl--def--train                      & appl--def--test                      & appl--def--val                      \\
                                  & Indefinite                      & appl--indef--all                    & appl--indef--train                    & appl--indef--test                    & appl--indef--val                    \\
    \midrule
    \multirow{9}{*}{\makecell{Rejection                                                                                                                                                                                        \\Reason}} & Total       & rej--total--all    & rej--total--train    & rej--total--test    & rej--total--val    \\
    \cmidrule(lr){2-6}
                                  & Antecedent Basis                & rej--antecedent-basis--all          & rej--antecedent-basis--train          & rej--antecedent-basis--test          & rej--antecedent-basis--val          \\
                                  & Undefined Term                  & rej--undefined-term--all            & rej--undefined-term--train            & rej--undefined-term--test            & rej--undefined-term--val            \\
                                  & Relative Term                   & rej--relative-term--all             & rej--relative-term--train             & rej--relative-term--test             & rej--relative-term--val             \\
                                  & Exemplary Phrasing              & rej--exemplary-phrasing--all        & rej--exemplary-phrasing--train        & rej--exemplary-phrasing--test        & rej--exemplary-phrasing--val        \\
                                  & Functional Claiming             & rej--functional-claiming--all       & rej--functional-claiming--train       & rej--functional-claiming--test       & rej--functional-claiming--val       \\
                                  & Contradicting Limitation        & rej--contradicting-limitations--all & rej--contradicting-limitations--train & rej--contradicting-limitations--test & rej--contradicting-limitations--val \\
                                  & \makecell{Omission of Essential                                                                                                                                                            \\Elements or Steps} & rej--omission-of-essential-element-or-step--all  & rej--omission-of-essential-element-or-step--train  & rej--omission-of-essential-element-or-step--test  & rej--omission-of-essential-element-or-step--val \\
    \bottomrule
\end{tabular}
    """.strip()

    n_total_samples = len(ds.samples)
    n_total_appl = len(set(s.application.number for s in ds.samples.values()))
    n_total_reasons = sum(
        len(sample.rejection.rejection_reasons)
        for sample in ds.samples.values()
        if sample.is_indefinite
    )
    all_reasons = set(
        r.category.replace(" ", "-")
        for sample in ds.samples.values()
        if sample.is_indefinite
        for r in sample.rejection.rejection_reasons
    )

    for split, sample_ids in (("all", (s for s in ds.samples)), *ds.splits.items()):
        samples = [ds.samples[sample_id] for sample_id in sample_ids]

        n_samples = len(samples)
        n_samples_pos = sum(s.is_indefinite for s in samples)
        n_samples_neg = sum(not s.is_indefinite for s in samples)
        tex_template = tex_template.replace(
            f"cl--total--{split}", rf"{n_samples} ({n_samples / n_total_samples * 100:.2f}\%)"
        )
        tex_template = tex_template.replace(
            f"cl--def--{split}", rf"{n_samples_pos} ({n_samples_pos / n_samples * 100:.2f}\%)"
        )
        tex_template = tex_template.replace(
            f"cl--indef--{split}", rf"{n_samples_neg} ({n_samples_neg / n_samples * 100:.2f}\%)"
        )

        n_claims = len(samples)
        n_claims_ind = sum(s.claim.independent for s in samples)
        n_claims_dep = sum(not s.claim.independent for s in samples)
        tex_template = tex_template.replace(
            f"cl--ind--{split}", rf"{n_claims_ind} ({n_claims_ind / n_claims * 100:.2f}\%)"
        )
        tex_template = tex_template.replace(
            f"cl--dep--{split}", rf"{n_claims_dep} ({n_claims_dep / n_claims * 100:.2f}\%)"
        )

        n_appl = len(set(s.application.number for s in samples))
        n_appl_pos = len(set(s.application.number for s in samples if s.is_indefinite))
        n_appl_neg = len(set(s.application.number for s in samples if not s.is_indefinite))
        tex_template = tex_template.replace(
            f"appl--total--{split}", rf"{n_appl} ({n_appl / n_total_appl * 100:.2f}\%)"
        )
        tex_template = tex_template.replace(
            f"appl--def--{split}", rf"{n_appl_pos} ({n_appl_pos / n_appl * 100:.2f}\%)"
        )
        tex_template = tex_template.replace(
            f"appl--indef--{split}", rf"{n_appl_neg} ({n_appl_neg / n_appl * 100:.2f}\%)"
        )

        n_rej = sum(
            len(sample.rejection.rejection_reasons) for sample in samples if sample.is_indefinite
        )
        tex_template = tex_template.replace(
            f"rej--total--{split}", rf"{n_rej} ({n_rej / n_total_reasons * 100:.2f}\%)"
        )
        for reason in all_reasons:
            n_reason = sum(
                r.category.replace(" ", "-") == reason
                for sample in samples
                if sample.is_indefinite
                for r in sample.rejection.rejection_reasons
            )
            tex_template = tex_template.replace(
                f"rej--{reason}--{split}", rf"{n_reason} ({n_reason / n_rej * 100:.2f}\%)"
            )

    table = tex_template
    table = _unify_table_spacing(table)
    return table


def _unify_table_spacing(latex_table: str) -> str:
    def replace_ranges_with_text(text: str, ranges: list[tuple[int, int, str]]):
        new_text = ""
        last_end = 0
        for start, end, replacement in ranges:
            new_text += text[last_end:start] + replacement
            last_end = end
        return new_text + text[last_end:]

    all_numbers = list(re.finditer(r"(\d+) (\(\d+\.\d+\\%\))", latex_table))
    longest_abs = max(len(match.groups()[0]) for match in all_numbers)
    longest_per = max(len(match.groups()[1]) for match in all_numbers)

    def p(n):
        return rf"\phantom{{{'0'*n}}}"

    return replace_ranges_with_text(
        latex_table,
        [
            (
                match.start(),
                match.end(),
                rf"{p(longest_abs - len(match.groups()[0]))}{match.groups()[0]} {p(longest_per - len(match.groups()[1]))}{match.groups()[1]}",
            )
            for match in all_numbers
        ],
    )
