"""Real VLM inference. No room-answer fallback is used on failure."""
from __future__ import annotations

import base64
import copy
import io
import ipaddress
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import queue
import time
import urllib.request
import urllib.parse

ROOM_LABELS = ("classroom", "medical", "cafeteria")

PROMPT = ("Identify the room visible through the doorway. A classroom has student desks, "
          "chairs and a teaching board; a medical room has a hospital bed or medical equipment; "
          "a cafeteria has dining tables, kitchen or food equipment. "
          "Answer with exactly one word: classroom, medical, or cafeteria. "
          "If the room cannot be seen clearly answer unknown.")


def _label(text: str) -> str:
    words = set(re.findall(r"\b(?:classroom|medical|cafeteria)\b", text.lower()))
    if len(words) != 1 or "unknown" in text.lower():
        raise ValueError("VLM did not give one unambiguous room label: " + text[:160])
    return words.pop()


def assign_rooms(observations: list, min_margin: float = 1e-6) -> tuple[list[str], dict]:
    """Use the public one-room-per-class prior with actual image/VLM scores.

    No spatial room ordering is assumed. Missing scores (e.g. API backend) retain
    the original requirement that three independent labels must already be unique.
    """
    if not math.isfinite(min_margin) or min_margin < 0:
        raise ValueError('minimum assignment margin must be finite and nonnegative')
    if len(observations) != 3:
        raise ValueError("three actual room observations are required")
    if all("scores" in observation for observation in observations):
        for observation in observations:
            scores = observation["scores"]
            if (not isinstance(scores, dict) or set(scores) != set(ROOM_LABELS) or
                    any(type(value) not in (float, int) or not math.isfinite(value)
                        for value in scores.values())):
                raise ValueError("invalid VLM label likelihood scores")
        ranked = sorted(((sum(observations[i]["scores"][label] for i, label in enumerate(order)), order)
                         for order in itertools.permutations(ROOM_LABELS)), reverse=True)
        margin = ranked[0][0] - ranked[1][0]
        if margin <= max(1e-6, min_margin):
            raise ValueError("VLM scores do not distinguish a room assignment")
        return list(ranked[0][1]), {"method": "vlm_likelihood_unique_room_assignment",
            "unconstrained_labels": [o["label"] for o in observations],
            "score": ranked[0][0], "runner_up_margin": margin}
    labels = [observation["label"] for observation in observations]
    if set(labels) != set(ROOM_LABELS):
        raise ValueError("VLM labels not unique and likelihood scores unavailable")
    return labels, {"method": "independent_vlm_labels", "unconstrained_labels": labels}


def combine_views(observations: list) -> dict:
    """Average actual same-room view scores, without manufacturing a label."""
    if not observations:
        raise ValueError('at least one room view is required')
    if all('scores' in item for item in observations):
        for item in observations:
            scores = item['scores']
            if (not isinstance(scores, dict) or set(scores) != set(ROOM_LABELS)
                    or any(type(v) not in (int, float) or not math.isfinite(v)
                           for v in scores.values())):
                raise ValueError('invalid room view likelihood scores')
        scores = {label: sum(item['scores'][label] for item in observations) / len(observations)
                  for label in ROOM_LABELS}
        return {'label': max(scores, key=scores.get), 'scores': scores,
                'score_kind': 'mean_view_answer_sequence_log_likelihood',
                'views': observations}
    labels = [item.get('label') for item in observations]
    if len(set(labels)) != 1 or labels[0] not in ROOM_LABELS:
        raise ValueError('room views disagree and likelihood scores are unavailable')
    return {'label': labels[0], 'views': observations}


def _team_endpoint(value):
    """V2 inference may use an explicitly configured team-local server only.

    Literal addresses avoid DNS/proxy ambiguity. The caller must configure a
    team-owned host; being a private address alone cannot establish ownership.
    """
    parsed = urllib.parse.urlsplit(value)
    if (parsed.scheme not in ('http', 'https') or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment):
        raise ValueError('VLM endpoint must be a team-local HTTP(S) URL without credentials, query or fragment')
    try:
        host = '127.0.0.1' if parsed.hostname == 'localhost' else parsed.hostname
        address = ipaddress.ip_address(host)
        port = parsed.port
        if '%' in host or port == 0:
            raise ValueError('Invalid endpoint address or port')
    except ValueError as exc:
        raise ValueError('VLM endpoint requires a literal team LAN, Tailscale or loopback address') from exc
    networks = ('127.0.0.0/8', '10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16',
                '100.64.0.0/10', '::1/128', 'fc00::/7')
    if not any(address in ipaddress.ip_network(net) for net in networks):
        raise ValueError('Public VLM endpoints are not allowed under starter v2')
    netloc = f'[{address}]' if address.version == 6 else str(address)
    if port is not None:
        netloc += f':{port}'
    return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path.rstrip('/'), '', ''))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError('VLM server redirects are disabled; configure the team endpoint directly')


def classify_views(images, timeout: float = 120.) -> list[dict]:
    """One bounded CPU worker loads the local VLM once for all survey views."""
    if not images or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('images and a positive finite timeout are required')
    started = time.monotonic()
    if os.getenv('HAIC_VLM_BASE_URL'):
        results = []
        for image in images:
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError('VLM survey timeout')
            results.append(classify_room(image, timeout=remaining))
        return results
    if team_available():
        worker = RoomWorker()
        try:
            return worker.collect([worker.submit(image) for image in images], timeout)
        finally:
            worker.close()
    with tempfile.TemporaryDirectory(prefix='haic-room-survey-') as temp:
        paths = []
        for index, image in enumerate(images):
            path = Path(temp) / f'view-{index}.png'
            image.save(path)
            paths.append(str(path))
        completed = subprocess.run([sys.executable, '-m', 'custom.vlm', '--batch', *paths],
            text=True, capture_output=True, timeout=timeout, check=False,
            env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0'})
    if completed.returncode:
        raise RuntimeError('local VLM survey failed: ' + completed.stderr[-500:])
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    if not isinstance(result, list) or len(result) != len(images):
        raise ValueError('VLM worker returned an incomplete survey')
    return result


def classify_room(image, timeout: float = 65.0) -> dict:
    """PIL RGB image -> actual VLM label plus inference provenance."""
    api = os.getenv("HAIC_VLM_BASE_URL")
    if api:
        api = _team_endpoint(api)
        key = os.getenv("HAIC_VLM_API_KEY")
        model = os.getenv("HAIC_VLM_MODEL")
        if not model:
            raise RuntimeError("team vision server needs HAIC_VLM_MODEL")
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG")
        url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
        body = {"model": model, "max_tokens": 30, "temperature": 0, "messages": [
            {"role": "user", "content": [{"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": url}}]}]}
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(api + "/chat/completions",
            data=json.dumps(body).encode(), headers=headers)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        with opener.open(request, timeout=timeout) as response:
            text = json.load(response)["choices"][0]["message"]["content"]
        return {"label": _label(text), "text": text, "model": model, "backend": "team_local_api"}
    if team_available():
        return classify_views([image], timeout=timeout)[0]
    with tempfile.TemporaryDirectory(prefix="haic-room-") as temp:
        path = Path(temp) / "room.png"
        image.save(path)
        completed = subprocess.run([sys.executable, "-m", "custom.vlm", str(path)],
            text=True, capture_output=True, timeout=timeout, check=False,
            env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0'})
    if completed.returncode:
        raise RuntimeError("local VLM failed: " + completed.stderr[-500:])
    return json.loads(completed.stdout.strip().splitlines()[-1])


from custom.team13_models import team_available, worker_command


class RoomWorker:
    """Persistent GPU worker for synchronized single-location room inference.

    Same model loader, description scorer and neutral calibration as the batch
    worker (`_local_batch`); only the scheduling changes, so inference overlaps
    the walk to the next door instead of starting after the last view. The
    worker runs at lower CPU priority (nice 10) so simulator, localisation and
    control processes keep precedence while the robot is moving.
    """

    def __init__(self, niceness: int = 10):
        self._temp = tempfile.TemporaryDirectory(prefix='haic-room-stream-')
        self._stderr = open(Path(self._temp.name) / 'worker.err', 'w+')
        self._remote = team_available()
        if self._remote:
            command = worker_command('vlm')
        else:
            command = [os.environ['HAIC_VLM_PYTHON'], '-m', 'custom.m4_vlm', '--serve']
        if niceness and not self._remote:
            command = ['nice', '-n', str(int(niceness)), *command]
        self._process = subprocess.Popen(command, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=self._stderr, text=True, bufsize=1,
            env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0'})
        self._lines = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self._next_id = 0
        self._send_lock = threading.Lock()  # warm-up may be sent from another thread
        self._done = {}
        self.events = []

    def _read(self):
        for line in self._process.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _send(self, request):
        with self._send_lock:
            if self._process.poll() is not None:
                raise RuntimeError('local VLM worker exited: ' + self._error_tail())
            request = {**request, 'id': self._next_id}
            self._next_id += 1
            self._process.stdin.write(json.dumps(request) + '\n')
            self._process.stdin.flush()
            return request['id']

    def _error_tail(self):
        self._stderr.flush()
        self._stderr.seek(0)
        return self._stderr.read()[-500:]

    def warm(self, size):
        """Measure the neutral reference for this camera size before any view."""
        return self._send({'warm': [int(size[0]), int(size[1])]})

    def submit(self, image, threads=None, crop_center=320.) -> int:
        """Queue one view; `threads` (optional) sets the worker's CPU threads from now on."""
        request = {'crop_center': float(crop_center)}
        if self._remote:
            buffer = io.BytesIO()
            image.save(buffer, format='PNG')
            request['png'] = base64.b64encode(buffer.getvalue()).decode('ascii')
        else:
            path = Path(self._temp.name) / f'view-{self._next_id}.png'
            image.save(path)
            request['path'] = str(path)
        if threads:
            request['threads'] = int(threads)
        return self._send(request)

    def collect(self, tickets, timeout: float) -> list[dict]:
        """Results for `tickets`, in order; bounded by one overall timeout."""
        if not math.isfinite(timeout) or timeout <= 0:
            raise TimeoutError('VLM survey timeout')
        deadline = time.monotonic() + timeout
        while not all(ticket in self._done for ticket in tickets):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('VLM survey timeout')
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError('VLM survey timeout') from None
            if line is None:
                self._process.wait(timeout=5)
                raise RuntimeError('local VLM worker exited: ' + self._error_tail())
            reply = json.loads(line)
            if 'error' in reply:
                raise RuntimeError('local VLM worker failed: ' + str(reply['error'])[-500:])
            if 'result' in reply:
                self._done[reply['id']] = reply['result']
            else:
                self.events.append(reply)
        return [self._done[ticket] for ticket in tickets]

    def close(self):
        try:
            if self._process.poll() is None:
                self._process.terminate()
                try:self._process.wait(timeout=3)
                except subprocess.TimeoutExpired:self._process.kill();self._process.wait()
        finally:
            self._stderr.close();self._temp.cleanup()


def _cpu_inference_dtype(torch):
    """Opt-in BF16 on CPUs with native BF16; default retains reference FP32.

    HAIC_VLM_PRECISION is an explicit deployment choice. Unsupported machines
    keep FP32 so loading the submission does not require new hardware.
    """
    precision = os.getenv('HAIC_VLM_PRECISION', 'float32').lower()
    if precision not in ('float32', 'bfloat16'):
        raise ValueError('HAIC_VLM_PRECISION must be float32 or bfloat16')
    if precision == 'bfloat16':
        try:
            flags = Path('/proc/cpuinfo').read_text()
        except OSError:
            flags = ''
        if 'avx512_bf16' in flags or 'amx_bf16' in flags:
            return torch.bfloat16
    return torch.float32


def _load_local_model():
    import torch
    from transformers import AutoConfig, AutoModelForVision2Seq, AutoProcessor

    default = Path(__file__).resolve().parent / "models" / "SmolVLM-500M-Instruct"
    model_name = os.getenv("HAIC_VLM_MODEL", str(default))
    if model_name == str(default) and not (default / "config.json").is_file():
        raise RuntimeError("SmolVLM weights missing at custom/models/SmolVLM-500M-Instruct")
    torch.set_num_threads(max(1, int(os.getenv("HAIC_VLM_THREADS", "4"))))
    started = time.monotonic()
    processor = AutoProcessor.from_pretrained(model_name, local_files_only=True)
    # The deployed SmolVLM uses Idefics3, whose installed CPU SDPA path was
    # checked against eager inference on actual camera frames. Preserve the
    # previous backend for other user-selected model architectures.
    config = AutoConfig.from_pretrained(model_name, local_files_only=True)
    attention = 'sdpa' if config.model_type == 'idefics3' else 'eager'
    model = AutoModelForVision2Seq.from_pretrained(model_name, torch_dtype=torch.bfloat16,
        config=config, attn_implementation=attention, local_files_only=True).to('cuda').eval()
    load_seconds = time.monotonic() - started
    return model, processor, model_name, attention, load_seconds


def _description_scorer(model, processor, model_name):
    from custom.mission_4.room_scoring_fast import DESCRIPTION_PROMPT, DESCRIPTIONS

    def score(path):
        return _score_image(path, model, processor, model_name,
                            prompt_text=DESCRIPTION_PROMPT, answers=DESCRIPTIONS)
    return score


def _serve():
    """Line protocol on stdin/stdout for RoomWorker: one JSON request per line."""
    import torch
    from custom.mission_4.room_scoring_fast import neutral_reference, score_room_image
    out, sys.stdout = sys.stdout, sys.stderr  # keep library prints off the reply stream
    model, processor, model_name, attention, load_seconds = _load_local_model()
    score = _description_scorer(model, processor, model_name)
    calibration_cache = {}
    first = True
    for line in sys.stdin:
        request = json.loads(line)
        reply = {'id': request.get('id')}
        started = time.monotonic()
        try:
            if request.get('threads'):
                torch.set_num_threads(max(1, int(request['threads'])))
            if 'warm' in request:
                neutral_reference(request['warm'], score, calibration_cache)
                reply['warm_seconds'] = time.monotonic() - started
                reply['load_seconds'] = load_seconds
            else:
                result = score_room_image(request['path'], score, calibration_cache)
                result['load_seconds'] = load_seconds if first else 0.
                result['inference_seconds'] = time.monotonic() - started
                result['attention_implementation'] = attention
                result['worker'] = 'streaming'
                result['threads'] = torch.get_num_threads()
                first = False
                reply['result'] = result
        except Exception as exc:  # report, keep serving; caller decides
            reply['error'] = f'{type(exc).__name__}: {exc}'
        out.write(json.dumps(reply) + '\n')
        out.flush()


def _local_batch(image_paths: list[str]) -> list[dict]:
    from custom.mission_4.room_scoring_fast import score_room_image

    model, processor, model_name, attention, load_seconds = _load_local_model()
    results = []
    calibration_cache = {}
    score = _description_scorer(model, processor, model_name)
    for image_path in image_paths:
        started = time.monotonic()
        result = score_room_image(image_path, score, calibration_cache)
        result['load_seconds'] = load_seconds if not results else 0.
        result['inference_seconds'] = time.monotonic() - started
        result['attention_implementation'] = attention
        results.append(result)
    return results


def _score_image(image_path, model, processor, model_name, *, prompt_text=None, answers=None,
                 last_logit_only=True):
    import torch
    from PIL import Image

    messages = [{"role": "user", "content": [{"type": "image"},
                  {"type": "text", "text": PROMPT if prompt_text is None else prompt_text}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=[Image.open(image_path).convert("RGB")],
                       return_tensors="pt")
    # Cast only floating image inputs; token IDs and masks remain integers.
    inputs = inputs.to(device=model.device, dtype=model.dtype)
    scores = {}
    # Encode the image/prompt once. Candidate answers share this exact prefix.
    # This is teacher-forced conditional log likelihood; no ground truth is used.
    # Only the final prefix token predicts the first answer token. Earlier
    # vocabulary projections are discarded by this scorer, so avoid allocating
    # them when the model explicitly supports selective logits. Answer tokens
    # still require all logits, and each candidate retains its own cache copy.
    selective = (last_logit_only and
                 'logits_to_keep' in inspect.signature(model.forward).parameters)
    with torch.inference_mode():
        prefix = model(**inputs, use_cache=True, **({'logits_to_keep': 1} if selective else {}))
        first_log_probs = torch.log_softmax(prefix.logits[:, -1, :].float(), dim=-1)
    for label in ROOM_LABELS:
        suffix = processor.tokenizer(label if answers is None else answers[label],
            add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
        score = first_log_probs[0, suffix[0, 0]].item()
        if suffix.shape[1] > 1:
            attention = torch.cat((inputs["attention_mask"], torch.ones_like(suffix[:, :-1])), dim=1)
            with torch.inference_mode():
                continuation = model(input_ids=suffix[:, :-1], attention_mask=attention,
                    past_key_values=copy.deepcopy(prefix.past_key_values), use_cache=False)
                log_probs = torch.log_softmax(continuation.logits.float(), dim=-1)
                score += log_probs.gather(-1, suffix[:, 1:].unsqueeze(-1)).sum().item()
        if not math.isfinite(score):
            raise RuntimeError("nonfinite VLM likelihood")
        scores[label] = score
    label = max(scores, key=scores.get)
    return {"label": label, "text": label, "text_kind": "highest_likelihood_candidate", "scores": scores,
            "score_kind": "answer_sequence_log_likelihood",
            "model": model_name, "backend": "local-cuda", "precision": str(model.dtype)}


def _local(image_path: str) -> dict:
    return _local_batch([image_path])[0]


def _serve():
    import torch,numpy as np
    from PIL import Image
    from pathlib import Path
    out,sys.stdout=sys.stdout,sys.stderr
    model,processor,name,attention,load=_load_local_model()
    head_path=Path(__file__).resolve().parent/'mission_4/room_head.npz'
    head=np.load(head_path)
    head_sha256=__import__('hashlib').sha256(head_path.read_bytes()).hexdigest()
    def feature(image):
        prompt=processor.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':'What type of room is visible through the doorway?'}]}],add_generation_prompt=True)+'A'
        inputs=processor(text=prompt,images=[image],return_tensors='pt').to(device=model.device,dtype=model.dtype)
        with torch.inference_mode():
            output=model(**inputs,use_cache=False,output_hidden_states=True,logits_to_keep=1)
            h=output.hidden_states[-1][0].float();a=h[-1];b=h[inputs['input_ids'][0]==model.config.image_token_id].mean(0)
            return torch.cat((a/a.norm(),b/b.norm())).cpu().numpy()
    def crop(image,u,width,height):
        left=round(u)-width//2;roi=Image.new('RGB',(width,height),(127,127,127))
        lo=max(0,left);hi=min(image.width,left+width)
        if hi>lo:roi.paste(image.crop((lo,0,hi,height)),(lo-left,0))
        return roi
    for line in sys.stdin:
        request=json.loads(line);reply={'id':request.get('id')};started=time.monotonic()
        try:
            if 'warm' in request:
                feature(Image.new('RGB',(320,480),(127,127,127)))
                reply['warm_seconds']=time.monotonic()-started
            else:
                if 'png' in request:
                    if len(request['png']) > 4_000_000:
                        raise ValueError('Remote camera frame is too large')
                    buffer = io.BytesIO(base64.b64decode(request['png'], validate=True))
                    with Image.open(buffer) as frame:
                        image = frame.convert('RGB')
                else:
                    with Image.open(request['path']) as frame:
                        image = frame.convert('RGB')
                u = float(request['crop_center'])
                if image.size!=(640,480) or not math.isfinite(u) or not 128<=u<=512:raise ValueError('Camera crop quality gate failed')
                vec=np.concatenate((feature(crop(image,u,320,480)),feature(crop(image,u,224,360))))
                scores=(vec-head['mean'])@head['weights']+head['bias'];labels=('classroom','medical','cafeteria');label=labels[int(scores.argmax())]
                reply['result']={'label':label,'scores':dict(zip(labels,scores.tolist())),'score_kind':'trained_canonical_frozen_vlm_features_ridge','model':name,'backend':'local-cuda','precision':str(model.dtype),'inference_seconds':time.monotonic()-started,'load_seconds':load,'crop_center':u,'crop_sizes':[[320,480],[224,360]],'head_sha256':head_sha256,'head_training':'v4 synchronized training cases 0,3,4; cases 1,2,5 held out'}
        except Exception as exc:reply['error']=f'{type(exc).__name__}: {exc}'
        out.write(json.dumps(reply)+'\n');out.flush()


if __name__ == "__main__":
    if sys.argv[1] == '--serve':
        _serve()
    elif sys.argv[1] == '--batch':
        print(json.dumps(_local_batch(sys.argv[2:])))
    else:
        print(json.dumps(_local(sys.argv[1])))
