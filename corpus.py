"""Frozen-source CPU E5 retrieval: top six seeds and adjacent same-page text."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from evidence_loading import visible_result, text_unit
from backend import CountingDeadline

VERSION = "pv26-e5-cpu-400-overlap40-v1"
LIMITATION = "Only retrieved text is covered; tables, figures, reading order and footnotes are not fully clinically verified."


def _sha(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_encoder(path):
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(0)
    return SentenceTransformer(str(path), device="cpu", local_files_only=True)


def _model_snapshot(path):
    path = Path(path)
    files = {p.relative_to(path).as_posix(): _sha(p) for p in sorted(path.rglob("*")) if p.is_file() and ".git" not in p.parts}
    if not files:
        raise ValueError("local encoder files missing")
    return files


def _assets(path):
    path = Path(path)
    sources, pages, snapshot = {}, {}, {"registry.json": _sha(path / "registry.json")}
    for source in _json(path / "registry.json")["sources"]:
        sid = source["source_id"]
        if not re.fullmatch(r"PV26-S\d{3}", sid) or sid in sources:
            raise ValueError("invalid/duplicate source ID")
        digest = source.get("sha256", source.get("source_pdf_sha256", source.get("source_sha256")))
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("invalid PDF hash: " + sid)
        sources[sid] = dict(source, sha256=digest)
        relative = "extracted/" + sid + ".json"
        snapshot[relative] = _sha(path / relative)
        extracted = _json(path / relative)
        if extracted["source"]["source_id"] != sid or extracted["source"]["sha256"] != digest:
            raise ValueError("extraction/PDF identity mismatch: " + sid)
        for row in extracted["pages"]:
            page = row["pdf_page"]
            if type(page) is not int or not 1 <= page <= source["pdf_pages"] or (sid, page) in pages:
                raise ValueError("invalid/duplicate PDF page")
            pages[sid, page] = row
    return sources, pages, snapshot


def _segments(text, tokenizer, prefix, overlap=40):
    """Slice original characters; measure the actual prefixed tokenizer input."""
    start = 0
    while start < len(text):
        low, high = start + 1, len(text)
        end = start
        while low <= high:
            middle = (low + high) // 2
            count = len(tokenizer(prefix + text[start:middle], truncation=False, verbose=False)["input_ids"])
            if count <= 400:
                end, low = middle, middle + 1
            else:
                high = middle - 1
        if end == start:
            raise ValueError("encoder cannot fit one character")
        yield start, end
        if end == len(text):
            break
        offsets = tokenizer(text[start:end], add_special_tokens=False, return_offsets_mapping=True, truncation=False)["offset_mapping"]
        next_start = start + offsets[-overlap][0] if overlap and len(offsets) > overlap else end
        start = max(start + 1, next_start)


def _corrections(source, page):
    return [(notice, location) for notice in source.get("published_corrections", [])
            for location in notice.get("locations", []) if location["pdf_page"] == page]


def _unavailable(source, page, row):
    if not row or row.get("error") or row.get("status") != "text_extracted" or not row.get("text", "").strip():
        return "no verified extracted text for requested page"
    if source["retrieval_policy"]["mode"] == "requires_correction_overlay":
        if not source.get("published_corrections"):
            return "required correction overlay unavailable"
        if any(n.get("access") != "official_full_text_retrieved" or not n.get("doi") or not loc.get("change") for n, loc in _corrections(source, page)):
            return "affected page correction is not verified/available"
    return None


def build_index(assets_dir, index_dir, encoder_path):
    sources, pages, snapshot = _assets(assets_dir)
    encoder = _load_encoder(encoder_path)
    if encoder.max_seq_length < 400:
        raise ValueError("encoder maximum sequence is smaller than chunk budget")
    chunks = []
    for (sid, page), row in sorted(pages.items()):
        if not row.get("text", "").strip() or row.get("error") or row.get("status") != "text_extracted":
            continue
        for start, end in _segments(row["text"], encoder.tokenizer, "passage: "):
            chunks.append(dict(source_id=sid, evidence_id=f"{sid}:p{page}:c{start}-{end}",
                               pdf_pages=[page], start=start, end=end, original_text=row["text"][start:end],
                               source_sha256=sources[sid]["sha256"],
                               correction_refs=list(dict.fromkeys(n["doi"] for n, _ in _corrections(sources[sid], page) if n.get("doi")))))
    if not chunks:
        raise ValueError("no extracted source text")
    vectors = np.asarray(encoder.encode(["passage: " + row["original_text"] for row in chunks],
                                       batch_size=32, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
    if vectors.shape != (len(chunks), 384) or not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
        raise ValueError("invalid embedding vectors")
    target = Path(index_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / "index.json").write_text(json.dumps(chunks, ensure_ascii=False, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    np.save(target / "vectors.npy", vectors, allow_pickle=False)
    manifest = dict(version=VERSION, asset_files=snapshot, model_files=_model_snapshot(encoder_path),
                    chunk_tokens_max=400, overlap_tokens=40, vector_shape=list(vectors.shape),
                    index_sha256=_sha(target / "index.json"), vectors_sha256=_sha(target / "vectors.npy"))
    (target / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
    return manifest


class Corpus:
    def __init__(self, assets_dir, index_dir, encoder_path, token_count, evidence_tokens=6000,
                 retrieval_mode='vector_legacy', reranker_path=None, trace=None):
        if retrieval_mode not in ('vector_legacy','hybrid_rerank'):
            raise ValueError('Unknown retrieval mode')
        self.retrieval_mode, self.trace = retrieval_mode, trace or (lambda row: None)
        self.evidence_tokens = evidence_tokens
        self.sources, self.pages, snapshot = _assets(assets_dir)
        self.token_count, self.encoder_path, self.encoder = token_count, encoder_path, None
        target = Path(index_dir)
        self.manifest = _json(target / "manifest.json")
        if self.manifest["version"] != VERSION or self.manifest["asset_files"] != snapshot or self.manifest["model_files"] != _model_snapshot(encoder_path):
            raise ValueError("index/asset/encoder snapshot mismatch")
        if self.manifest["index_sha256"] != _sha(target / "index.json") or self.manifest["vectors_sha256"] != _sha(target / "vectors.npy"):
            raise ValueError("index content hash mismatch")
        self.chunks, self.vectors = _json(target / "index.json"), np.load(target / "vectors.npy", allow_pickle=False)
        if self.vectors.shape != (len(self.chunks), 384) or not np.isfinite(self.vectors).all():
            raise ValueError("invalid index vectors")
        self.by_page = {}
        for i, row in enumerate(self.chunks):
            key = (row["source_id"], row["pdf_pages"][0])
            if row["original_text"] != self.pages[key]["text"][row["start"]:row["end"]] or row["source_sha256"] != self.sources[key[0]]["sha256"]:
                raise ValueError("index text/source mismatch")
            self.by_page.setdefault(key, []).append(i)
        if retrieval_mode == 'hybrid_rerank':
            from retrieval import BM25, Reranker, TOKENIZATION_VERSION
            self.lexical = BM25([c['original_text'] for c in self.chunks])
            self.lexical_identity = dict(index_sha256=self.manifest['index_sha256'], tokenizer=TOKENIZATION_VERSION)
            self.reranker = Reranker(reranker_path)
            self.encoder = _load_encoder(encoder_path)

    @staticmethod
    def _result(requested, error=None):
        return dict(status="failed" if error else "empty", evidence=[], coverage=dict(requested=requested, read=[], limitations=[LIMITATION]),
                    omitted=[], error=dict(code="invalid_request", message=error) if error else None)

    def _finish(self, result, candidates):
        result["evidence"] = candidates
        measure = (lambda: self.token_count(json.dumps(visible_result(result),ensure_ascii=False))) if getattr(self,'retrieval_mode','vector_legacy')=='hybrid_rerank' else (lambda: self.token_count(self.render(result)))
        while True:
            result["coverage"]["read"] = list(dict.fromkeys(f"{r['source_id']}:pdf_page:{p}" for r in result["evidence"] for p in r["pdf_pages"]))
            result["status"] = ("partial" if result["omitted"] else "ok") if result["evidence"] else ("insufficient_data" if result["omitted"] else "empty")
            if not result['evidence'] or measure() <= self.evidence_tokens:
                break
            if getattr(self,'evidence_flow',False):
                from evidence_loading import atomic_sets
                last=result['evidence'][-1]['evidence_id'];ids=next(g for g in atomic_sets(result['evidence']) if last in g)
                removed=[r for r in result['evidence'] if r['evidence_id'] in ids]
                result['evidence']=[r for r in result['evidence'] if r not in removed]
                result['omitted'].append(dict(reference=ids,reason='complete_requested_group_exceeds_available_capacity'))
                continue
            row = result["evidence"].pop()
            result["omitted"].append(dict(reference=row["evidence_id"], reason=f"evidence budget {self.evidence_tokens}; whole original text omitted"))
        if getattr(self,'retrieval_mode','vector_legacy')=='hybrid_rerank' and measure()>self.evidence_tokens:
            return self._budget_failure(result)
        return result

    def _eligible(self, source_ids, source_types, result):
        allowed=set(self.sources if source_ids is None else source_ids)
        if any(s not in self.sources for s in allowed): raise ValueError('Unknown source ID')
        eligible=[]
        for (sid,page),positions in self.by_page.items():
            if sid not in allowed or source_types and self.sources[sid].get('source_type') not in source_types: continue
            if source_ids is None and self.sources[sid]['retrieval_policy']['mode']=='historical_only': continue
            reason=_unavailable(self.sources[sid],page,self.pages.get((sid,page)))
            if reason: result['omitted'].append(dict(reference=f'{sid}:pdf_page:{page}',reason=reason))
            else: eligible.extend(positions)
        result['coverage']['historical_notice']=[dict(source_id=s,notice=self.sources[s]['retrieval_policy'].get('required_notice','Historical version only.'))
            for s in sorted(allowed) if source_ids is not None and self.sources[s]['retrieval_policy']['mode']=='historical_only']
        return sorted(eligible)

    def search(self, query, source_ids=None, source_types=None):
        result = self._result(dict(query=query, source_ids=source_ids,source_types=source_types))
        if not isinstance(query, str) or not query.strip() or (source_ids is not None and
                (not isinstance(source_ids, list) or any(not isinstance(s, str) or s not in self.sources for s in source_ids) or len(set(source_ids)) != len(source_ids))):
            return self._result(result["coverage"]["requested"], "invalid query or source IDs")
        if source_types is not None and (not isinstance(source_types,list) or any(not isinstance(t,str) for t in source_types)):
            return self._result(result['coverage']['requested'],'invalid source types')
        if getattr(self,'retrieval_mode','vector_legacy')=='hybrid_rerank':
            return self._hybrid(query,source_ids,source_types,result)
        if source_types:
            # Preserve default historical exclusion while allowing explicit historical IDs.
            source_ids=[sid for sid in (self.sources if source_ids is None else source_ids)
                if self.sources[sid].get('source_type') in source_types and (source_ids is not None or self.sources[sid]['retrieval_policy']['mode']!='historical_only')]
        allowed = set(self.sources if source_ids is None else source_ids)
        for sid in sorted(allowed):
            if source_ids is None and self.sources[sid]["retrieval_policy"]["mode"] == "historical_only":
                result["omitted"].append(dict(reference=sid, reason="historical_only; excluded from default search"))
        allowed = {s for s in allowed if source_ids is not None or self.sources[s]["retrieval_policy"]["mode"] != "historical_only"}
        eligible = []
        for key, positions in self.by_page.items():
            if key[0] not in allowed:
                continue
            reason = _unavailable(self.sources[key[0]], key[1], self.pages[key])
            if reason:
                result["omitted"].append(dict(reference=f"{key[0]}:pdf_page:{key[1]}", reason=reason))
            else:
                eligible.extend(positions)
        if not eligible:
            return self._finish(result, [])
        try:
            if self.encoder is None:
                self.encoder = _load_encoder(self.encoder_path)
            segments = list(_segments(query, self.encoder.tokenizer, "query: ", overlap=0))
            encoded = self.encoder.encode(["query: " + query[a:b] for a, b in segments], normalize_embeddings=True, show_progress_bar=False)
            vector = np.asarray(encoded, dtype=np.float32).mean(axis=0)
            if vector.shape != (384,) or not np.isfinite(vector).all() or np.linalg.norm(vector) == 0:
                raise ValueError("invalid query embedding")
        except Exception as exc:
            result["status"], result["error"] = "failed", dict(code="retrieval_failed", message=str(exc) or type(exc).__name__)
            return result
        vector /= np.linalg.norm(vector)
        seeds = sorted(eligible, key=lambda i: (-float(self.vectors[i] @ vector), i))[:6]
        chosen = []
        for i in seeds:
            row = self.chunks[i]
            page = self.by_page[row["source_id"], row["pdf_pages"][0]]
            at = page.index(i)
            for neighbor in [i] + page[max(0, at - 1):at] + page[at + 1:at + 2]:
                if neighbor not in chosen:
                    chosen.append(neighbor)
        result["coverage"]["limitations"] += ["top6+same-page-adjacent; not full-page/paragraph/footnote closure",
            f"query_segments={len(segments)}; mean-pooling normalized segment vectors; truncated=false",
            "seed_ids=" + ",".join(self.chunks[i]["evidence_id"] for i in seeds)]
        return self._finish(result, [{k: v for k, v in self.chunks[i].items() if k not in ("start", "end")} for i in chosen])

    def _hybrid(self,query,source_ids,source_types,result):
        import time
        from retrieval import rrf
        began=time.monotonic(); eligible=self._eligible(source_ids,source_types,result)
        if not eligible: return self._finish(result,[])
        dense,lexical,components=[],[],{}
        try:
            segments=list(_segments(query,self.encoder.tokenizer,'query: ',overlap=0))
            vector=np.asarray(self.encoder.encode(['query: '+query[a:b] for a,b in segments],normalize_embeddings=True,show_progress_bar=False),dtype=np.float32).mean(axis=0)
            if vector.shape!=(384,) or not np.isfinite(vector).all() or np.linalg.norm(vector)==0: raise ValueError('invalid query embedding')
            vector/=np.linalg.norm(vector)
            dense=sorted(eligible,key=lambda i:(-float(self.vectors[i]@vector),i))[:20]
            components['dense']='ok'
        except Exception as exc: components['dense']='failed: '+str(exc)
        try:
            lexical=self.lexical.rank(query,eligible); components['lexical']='ok'
        except Exception as exc: components['lexical']='failed: '+str(exc)
        fused=rrf(dense,lexical); ranked=fused[:16]; scores=None; detail=None
        if not fused:
            result['coverage']['components']=components
            if all(v.startswith('failed') for v in components.values()):
                result.update(status='failed',error=dict(code='retrieval_failed',message='Both retrieval components failed'))
            return self._finish(result,[]) if result['status']!='failed' else result
        try:
            scores,detail=self.reranker.score(query,[self.chunks[r['index']]['original_text'] for r in ranked])
            if scores is None:
                components['reranker']='skipped: '+detail['reason']
            else:
                ranked=[dict(row,rerank_score=score) for row,score in zip(ranked,scores)]
                ranked.sort(key=lambda row:(-row['rerank_score'],-row['rrf_score'],row['index']))
                components['reranker']='ok'
        except Exception as exc:
            components['reranker']='failed: '+str(exc)
            detail=getattr(exc,'details',None)
        seeds=[r['index'] for r in ranked[:6]]
        result['coverage'].update(components=components,method='hybrid_rerank' if components['reranker']=='ok' else 'hybrid_rrf_without_rerank',
            lexical_snapshot=self.lexical_identity)
        result['seed_hits']=[dict(evidence_id=self.chunks[r['index']]['evidence_id'],source_id=self.chunks[r['index']]['source_id'],
            pdf_pages=self.chunks[r['index']]['pdf_pages'],source_sha256=self.chunks[r['index']]['source_sha256'],
            start=self.chunks[r['index']]['start'],end=self.chunks[r['index']]['end'],
            **{k:v for k,v in r.items() if k!='index'}) for r in ranked[:6]]
        result=self._windows(seeds,result)
        if result['evidence'] and any(v.startswith('failed') for v in components.values()): result['status']='partial'
        record=dict(event='retrieval_finished',query=query,components=components,dense=dense,lexical=lexical,fused=fused,
            rerank=detail,seed_hits=result.get('seed_hits',[]),seconds=time.monotonic()-began)
        self.last_retrieval_trace=record; self.trace(record)
        return result

    def _budget_failure(self,result):
        # Full requested ranges remain in raw trace; do not send oversized debug metadata.
        self.trace(dict(event='evidence_budget_failed',result=result)) if hasattr(self,'trace') else None
        failure=dict(status='insufficient_data',evidence=[],coverage=dict(read=[],limitations=['No original submitted; result metadata exceeds budget.']),
            omitted=[dict(reference='requested_ranges',reason='resource_budget; full ranges in raw trace')],
            error=dict(code='resource_budget',message='No evidence fits the tool budget'))
        windows=result.get('coverage',{}).get('page_windows',[])
        if windows:
            failure['coverage']['requested_windows']=[dict(source_id=w['source_id'],pdf_pages=w['requested_pages']) for w in windows]
        if self.token_count(json.dumps(failure,ensure_ascii=False))>self.evidence_tokens and not getattr(self,'evidence_flow',False):
            raise ValueError('Minimum honest evidence error exceeds tool budget')
        return failure

    def _windows(self,seeds,result):
        result['loading_contract']='text_units_v1'
        result['coverage']['page_windows']=[]; rows={}; seen=set(); available={}; unavailable={}; requests=[]
        for i in seeds:
            seed=self.chunks[i]; sid=seed['source_id']; p=seed['pdf_pages'][0]
            wanted=list(range(max(1,p-1),min(self.sources[sid]['pdf_pages'],p+1)+1))
            key=(sid,seed['source_sha256'],tuple(wanted),seed['evidence_id'])
            if key in seen: continue
            seen.add(key); additions={}
            for page in wanted:
                item=self.pages.get((sid,page)); reason=_unavailable(self.sources[sid],page,item)
                eid=f'{sid}:pdf_page:{page}'
                if reason: unavailable[sid,page]=reason
                else:
                    additions[eid]=dict(source_id=sid,evidence_id=eid,pdf_pages=[page],original_text=item['text'],source_sha256=seed['source_sha256'],
                        correction_refs=list(dict.fromkeys(n['doi'] for n,_ in _corrections(self.sources[sid],page) if n.get('doi'))))
            available.update(additions)
            units,unit_limit=text_unit(self,seed)
            requests.append((sid,p,additions,units))
            window=dict(seed_evidence_id=seed['evidence_id'],source_id=sid,source_sha256=seed['source_sha256'],
                requested_pages=wanted,acquired_pages=[],evidence_ids=[],missing_pages=wanted,semantic_complete=False,unit_limit=unit_limit)
            result['coverage']['page_windows'].append(window)

        def bounded_result(selected):
            # Budget final coverage for every hit before admitting any whole original.
            trial=json.loads(json.dumps(result)); trial['evidence']=list(selected.values())
            trial['coverage']['read']=list(selected)
            for window in trial['coverage']['page_windows']:
                sid=window['source_id']; wanted=window['requested_pages']
                window['acquired_pages']=[p for p in wanted if f'{sid}:pdf_page:{p}' in selected]
                window['evidence_ids']=[f'{sid}:pdf_page:{p}' for p in window['acquired_pages']]
                window['fragment_pages']=sorted({p for e in selected.values() if e['source_id']==sid for p in e['pdf_pages'] if p in wanted and p not in window['acquired_pages']})
                window['missing_pages']=[p for p in wanted if p not in window['acquired_pages']]
                budget_pages=[p for p in window['missing_pages'] if (sid,p) not in unavailable]
                if budget_pages:
                    window['omitted_reason']='whole_window_resource_budget' if window.get('unit_limit') else ('partial_page_text_unit' if window['fragment_pages'] else 'complete_text_unit_resource_budget')
                    trial['omitted'].append(dict(reference=dict(source_id=sid,pdf_pages=budget_pages),reason=window['omitted_reason']+'; full pages not acquired; fragment_pages identifies acquired ranges'))
                for p in window['missing_pages']:
                    if (sid,p) in unavailable:
                        trial['omitted'].append(dict(reference=f'{sid}:pdf_page:{p}',reason=unavailable[sid,p]))
            degraded=any(v.startswith('failed') for v in trial['coverage'].get('components',{}).values())
            trial['status']=('partial' if trial['omitted'] or degraded else 'ok') if selected else 'insufficient_data'
            if not selected:
                trial['error']=dict(code='resource_budget' if available else 'page_unavailable',message='No original page acquired')
            return trial

        if getattr(self,'evidence_flow',False):
            result['candidate_locations']=[dict(source_id=self.chunks[i]['source_id'],source_sha256=self.chunks[i]['source_sha256'],
                evidence_id=self.chunks[i]['evidence_id'],pdf_pages=self.chunks[i]['pdf_pages'],acquired=False) for i in seeds]
        for sid,p,additions,units in requests:
            if getattr(self,'evidence_flow',False) and not units:
                members=list(additions)
                additions={eid:dict(row,unit_members=members,structure_limit='Page-window context; paragraph/figure semantics unverified') for eid,row in additions.items()}
            seed_id=f'{sid}:pdf_page:{p}'
            seed_page={seed_id:available[seed_id]} if seed_id in available else {}
            choices=({r['evidence_id']:r for r in units},) if units else (additions,seed_page)
            for addition in choices:
                candidates=rows|addition
                for eid in rows.keys() & addition.keys():
                    members=list(dict.fromkeys(rows[eid].get('unit_members',[])+addition[eid].get('unit_members',[])))
                    if members:candidates[eid]=dict(candidates[eid],unit_members=members)
                    for field in ('alias_evidence_ids','alias_ranges'):
                        merged=rows[eid].get(field,[])[:]
                        for alias in addition[eid].get(field,[]):
                            if alias not in merged:merged.append(alias)
                        if merged:candidates[eid]=dict(candidates[eid],**{field:merged})
                trial=bounded_result(candidates)
                try:
                    fits=self.token_count(json.dumps(visible_result(trial),ensure_ascii=False))<=self.evidence_tokens
                except CountingDeadline:
                    partial=bounded_result(rows);partial['counting_stopped']=True
                    return partial
                if fits:
                    rows=candidates
                    break
        result=bounded_result(rows)
        try:
            if self.token_count(json.dumps(visible_result(result),ensure_ascii=False))>self.evidence_tokens: return self._budget_failure(result)
        except CountingDeadline:
            result['counting_stopped']=True
        return result

    def read_candidates(self, result):
        """Validated locations only: no text acquired, no clinical support implied."""
        if getattr(self,'evidence_flow',False) and isinstance(result,dict):
            rows=[]
            for hit in result.get('seed_hits',[]):
                if not any(all(hit.get(k)==c.get(k) for k in ('evidence_id','source_id','source_sha256','pdf_pages','start','end')) for c in self.chunks):continue
                sid=hit['source_id'];p=hit['pdf_pages'][0]
                if sid not in self.sources or hit['source_sha256']!=self.sources[sid]['sha256']:continue
                rows.append(dict(source_id=sid,source_sha256=hit['source_sha256'],seed_evidence_id=hit['evidence_id'],hit_pdf_pages=[p],
                    requested_window_pdf_pages=list(range(max(1,p-1),min(self.sources[sid]['pdf_pages'],p+1)+1)),first_read_pdf_pages=[p],acquired=False))
            return rows
        if not isinstance(result,dict) or result.get('status')!='insufficient_data' or result.get('evidence') or not isinstance(result.get('error'),dict) or result['error'].get('code')!='resource_budget':
            return []
        coverage=result.get('coverage'); hits=result.get('seed_hits')
        if not isinstance(coverage,dict) or not isinstance(hits,list): return []
        requested=coverage.get('requested',{})
        windows=coverage.get('page_windows')
        if not isinstance(requested,dict) or not isinstance(windows,list): return []
        ids=requested.get('source_ids');types=requested.get('source_types')
        if any(v is not None and (not isinstance(v,list) or any(not isinstance(x,str) for x in v)) for v in (ids,types)): return []
        rows=[];seen=set()
        for rank,hit in enumerate(hits[:6],1):
            if not isinstance(hit,dict): continue
            sid=hit.get('source_id');pages=hit.get('pdf_pages')
            if not isinstance(sid,str): continue
            source=self.sources.get(sid)
            if not source or not isinstance(pages,list) or len(pages)!=1 or type(pages[0]) is not int: continue
            p=pages[0]
            if not 1<=p<=source['pdf_pages']: continue
            if ids is not None and sid not in ids or types and source.get('source_type') not in types: continue
            if ids is None and source['retrieval_policy']['mode']=='historical_only': continue
            if hit.get('source_sha256')!=source['sha256'] or _unavailable(source,p,self.pages.get((sid,p))): continue
            if not any(all(hit.get(k)==self.chunks[i].get(k) for k in ('evidence_id','pdf_pages','source_sha256','start','end')) for i in self.by_page.get((sid,p),[])): continue
            wanted=list(range(max(1,p-1),min(source['pdf_pages'],p+1)+1))
            if not any(isinstance(w,dict) and w.get('source_id')==sid and w.get('source_sha256')==source['sha256'] and w.get('requested_pages')==wanted and w.get('omitted_reason')=='whole_window_resource_budget' for w in windows): continue
            key=(sid,source['sha256'],p)
            if key in seen: continue
            seen.add(key)
            rows.append(dict(source_id=sid,source_sha256=source['sha256'],seed_evidence_id=hit['evidence_id'],
                rank=rank,hit_pdf_pages=[p],requested_window_pdf_pages=wanted,first_read_pdf_pages=[p],acquired=False))
        return rows

    def read_source(self, source_id, pdf_pages):
        requested = dict(source_id=source_id, pdf_pages=pdf_pages)
        if not isinstance(source_id, str) or source_id not in self.sources or not isinstance(pdf_pages, list) or not 1 <= len(pdf_pages) <= 3:
            return self._result(requested, "invalid source or page request")
        if any(type(p) is not int or not 1 <= p <= self.sources[source_id]["pdf_pages"] for p in pdf_pages) or len(set(pdf_pages)) != len(pdf_pages):
            return self._result(requested, "invalid or duplicate PDF page")
        result, candidates, source = self._result(requested), [], self.sources[source_id]
        for page in pdf_pages:
            row = self.pages.get((source_id, page))
            reason = _unavailable(source, page, row)
            reference = f"{source_id}:pdf_page:{page}"
            if reason:
                result["omitted"].append(dict(reference=reference, reason=reason))
            else:
                candidates.append(dict(source_id=source_id, evidence_id=reference, original_text=row["text"], pdf_pages=[page],
                    source_sha256=source["sha256"], correction_refs=list(dict.fromkeys(n["doi"] for n, _ in _corrections(source, page)))))
        if getattr(self,'evidence_flow',False):
            for row in candidates:
                row['unit_members']=[r['evidence_id'] for r in candidates]
                row['structure_limit']='Explicit read window; paragraph/figure semantics unverified'
        return self._finish(result, candidates)

    def render_blocks(self, result):
        blocks = []
        for row in result["evidence"]:
            source = self.sources[row["source_id"]]
            policy = source["retrieval_policy"]
            header = f"[{row['evidence_id']}] {source['formal_title']} | year={source.get('version_year')} | revision={source.get('revision_date')} | approval={source.get('approval_date')} | PDF pages={row['pdf_pages']}"
            notices = [f"Version policy: {policy['mode']}; {policy.get('required_notice', '')}"]
            for page in row["pdf_pages"]:
                for notice, location in _corrections(source, page):
                    notices.append(f"CORRECTION {notice['doi']} PDF p{page} {location.get('section', '')}: {location['change']} Local status: {notice.get('local_status', 'unknown')}. Interpret the preserved original with this correction and its recorded local status.")
            blocks.append(header + "\n" + "\n".join(notices) + "\nORIGINAL TEXT:\n" + row["original_text"])
        blocks.append(f"Coverage: bounded original text; omitted={len(result.get('omitted', []))}; error={result.get('error')}. " + LIMITATION)
        return blocks

    def render(self, result):
        return "\n\n".join(self.render_blocks(result))
