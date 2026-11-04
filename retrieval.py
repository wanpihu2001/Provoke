"""Bounded lexical/fusion/cross-encoder scoring; never rewrites delivered originals."""
import hashlib
import json
from pathlib import Path
import re
import time
import unicodedata
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

TOKENIZATION_VERSION = 'nfkc-en-compound-number-cjk12-v1'
RERANKER_REVISION = '2cfc18c9415c912f9d8155881c133215df768a70'

def lexical_tokens(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    terms = re.findall(r'[a-z]+(?:[-_/][a-z0-9]+)*|\d+(?:\.\d+)?%?', text)
    for term in list(terms):
        if any(c in term for c in '-_/'):
            terms.extend(re.findall(r'[a-z]+|\d+(?:\.\d+)?', term))
    for run in re.findall(r'[\u3400-\u4dbf\u4e00-\u9fff]+', text):
        terms.extend(run)
        terms.extend(run[i:i+2] for i in range(len(run)-1))
    return terms

class BM25:
    def __init__(self, texts):
        self.vectorizer = CountVectorizer(tokenizer=lexical_tokens, token_pattern=None, lowercase=False)
        self.matrix = self.vectorizer.fit_transform(texts).astype(np.float32).tocsc()
        self.lengths = np.asarray(self.matrix.sum(axis=1)).ravel()
        self.average = max(float(self.lengths.mean()), 1)

    def scores(self, query):
        scores = np.zeros(self.matrix.shape[0], dtype=np.float64)
        for term in self.vectorizer.transform([query]).indices:
            column = self.matrix[:, term]
            tf = column.data
            idf = np.log1p((len(scores)-column.nnz+.5)/(column.nnz+.5))
            scores[column.indices] += idf*tf*2.2/(tf+1.2*(.25+.75*self.lengths[column.indices]/self.average))
        return scores

    def rank(self, query, eligible, limit=20):
        scores = self.scores(query)
        return sorted((i for i in eligible if scores[i]>0), key=lambda i:(-scores[i],i))[:limit]

def rrf(dense, lexical):
    rows = {}
    for name, ranking in [('dense_rank',dense),('lexical_rank',lexical)]:
        for rank,i in enumerate(dict.fromkeys(ranking),1):
            row=rows.setdefault(i,dict(index=i,rrf_score=0.0))
            row[name]=rank; row['rrf_score']+=1/(60+rank)
    return sorted(rows.values(),key=lambda r:(-r['rrf_score'],r['index']))

def rss_bytes():
    # Own server process only; no shared-service probes or configuration changes.
    path=Path('/proc/self/status')
    if not path.exists(): return None
    return int(re.search(r'^VmRSS:\s+(\d+)',path.read_text(),re.M)[1])*1024

class Reranker:
    def __init__(self, path):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch
        started=time.monotonic(); before=rss_bytes(); path=Path(path)
        manifest=json.loads((path/'provoke_model.json').read_text())
        if manifest['repo']!='BAAI/bge-reranker-base' or manifest['revision']!=RERANKER_REVISION:
            raise ValueError('Unapproved reranker identity/revision')
        required={'config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentencepiece.bpe.model'}
        if set(manifest['files'])!=required: raise ValueError('Incomplete reranker manifest')
        for name,record in manifest['files'].items():
            digest=hashlib.sha256()
            with (path/name).open('rb') as stream:
                for block in iter(lambda:stream.read(1048576),b''): digest.update(block)
            if digest.hexdigest()!=record['sha256']: raise ValueError('Reranker hash mismatch: '+name)
        torch.set_num_threads(4)
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True,
            use_safetensors=True).to('cpu').eval()
        self.identity={k:manifest[k] for k in ('repo','revision','files')}
        self.load_seconds=time.monotonic()-started
        self.load_rss_delta=None if before is None else rss_bytes()-before
        if self.load_rss_delta is not None and self.load_rss_delta>3*1024**3:
            raise MemoryError('Reranker extra RSS exceeds 3GiB adoption gate')

    def score(self,query,texts):
        import torch
        if len(texts)>16: raise ValueError('At most 16 reranker pairs')
        started=time.monotonic(); q=self.tokenizer.encode(query,add_special_tokens=False)
        scoring_query=query
        if len(q)>96:
            # A prefix can omit the actual question; keep the full-query fusion order.
            return None, dict(model=self.identity, status='skipped',
                reason='query_exceeds_complete_input_limit', query=query,
                query_tokens=len(q), query_token_limit=96,
                seconds=time.monotonic()-started, pairs=[])
        scoring_query_tokens=len(q)
        inputs=[]; details=[]
        for text in texts:
            p=self.tokenizer.encode(text,add_special_tokens=False)
            item=self.tokenizer(scoring_query,text,truncation='only_second',max_length=512,
                return_attention_mask=True)
            inputs.append(item)
            details.append(dict(query=query,passage=text,query_tokens=len(q),query_truncated=len(q)>96,
                scoring_query=scoring_query,scoring_query_tokens=scoring_query_tokens,
                passage_tokens=len(p),passage_truncated=scoring_query_tokens+len(p)+self.tokenizer.num_special_tokens_to_add(pair=True)>512,
                input_ids=item['input_ids']))
        scores=[]
        with torch.inference_mode():
            for start in range(0,len(inputs),4):
                batch=self.tokenizer.pad(inputs[start:start+4],padding=True,return_tensors='pt')
                scores.extend(self.model(**batch).logits.reshape(-1).float().tolist())
        if len(scores)!=len(texts) or not np.isfinite(scores).all(): raise ValueError('Invalid reranker scores')
        elapsed=time.monotonic()-started
        for item,score in zip(details,scores): item['score']=score
        detail=dict(model=self.identity,seconds=elapsed,pairs=details)
        if elapsed>10:
            error=TimeoutError(f'Reranker warm adoption gate exceeded: {elapsed:.3f}s > 10s')
            error.details=detail
            raise error
        return scores,detail
