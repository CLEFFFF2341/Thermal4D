"""Summarize observed birth, pruning and budget decisions by DTG routing stage."""
import re
from run_density import BASE, HERE, digest, read, save


def summarize(rows):
    fields=("before","after","clones","split_parents","pruned_outside_split_parents",
            "candidates_before_cap","rejected_by_budget")
    totals={k:sum(r[k] for r in rows) for k in fields[2:]}
    assert totals["candidates_before_cap"] == totals["clones"] + totals["split_parents"] + totals["rejected_by_budget"]
    assert rows[-1]["after"]-rows[0]["before"] == totals["clones"] + totals["split_parents"] - totals["pruned_outside_split_parents"]
    hist=[sum(r["sampled_rgb_visibility_last_batch"][k] for r in rows) for k in range(5)]
    return dict(events=len(rows),first_step=rows[0]["step"],last_step=rows[-1]["step"],
                points_before=rows[0]["before"],points_after=rows[-1]["after"],**totals,
                fraction_of_candidates_rejected=totals["rejected_by_budget"]/totals["candidates_before_cap"],
                budget_bound_events=sum(r["rejected_by_budget"]>0 for r in rows),
                pooled_last_minibatch_fraction_visible_in_k_views=[n/sum(hist) for n in hist],
                two_or_more_views_among_visible=sum(hist[2:])/sum(hist[1:]))


if __name__ == "__main__":
    rows=read(HERE/"events.json")
    train=read(HERE/"train.json")
    assert digest(HERE/"events.json") == train["events_sha256"] and len(rows)==194
    original_log=BASE.report/"process/train/stdout.log"
    assert digest(original_log)==read(BASE.report/"process/train/exit.json")["streams_sha256"][str(original_log)]
    records=re.findall(rb"iteration (\d+): ([\d,]+) Gaussians after density control",original_log.read_bytes())
    original_counts={int(step):int(n.replace(b",",b"")) for step,n in records}
    at_step={r["step"]:r for r in rows}
    assert len(original_counts)==14 and all(k in at_step for k in original_counts)
    bound=[r for r in rows if r["rejected_by_budget"]]
    save(HERE/"trajectory.json",dict(events_sha256=digest(HERE/"events.json"),original_log_sha256=digest(original_log),
         original_vs_port_point_counts={str(k):[v,at_step[k]["after"]] for k,v in original_counts.items()},
         first_budget_bound_event=bound[0] if bound else None,all=summarize(rows),
         stages={"AB":summarize([r for r in rows if not r["shared_modality_score"]]),
                 "C":summarize([r for r in rows if r["shared_modality_score"]])}))
