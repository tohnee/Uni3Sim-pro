import importlib.util
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import unittest


class Completion(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.path=="/v1/completions"
        assert body["prompt"]==[31,32] and body["return_token_ids"] and body["ignore_eos"]
        rid="cmpl-"+self.headers["X-Request-Id"]
        self.send_response(200);self.send_header("Content-Type","text/event-stream");self.end_headers()
        frames=[dict(id=rid,choices=[dict(index=0,text="",token_ids=[])]),
                dict(id=rid,choices=[dict(index=0,text="xy",token_ids=[5,6])]),
                dict(id=rid,choices=[dict(index=0,text="",token_ids=[],finish_reason="length")]),
                dict(id=rid,choices=[],usage=dict(prompt_tokens=2,completion_tokens=2))]
        for msg in frames:
            self.wfile.write(("data: "+json.dumps(msg)+"\r\n\r\n").encode())
        self.wfile.write(b"data: [DONE]\r\n\r\n")


class CalibrationIOTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("uni3sim_pro.vllm_client"),"missing actual SSE client")
        from uni3sim_pro import vllm_client
        self.c=vllm_client

    def test_wire_chunks_and_request_id_match_official_completion_envelope(self):
        with ThreadingHTTPServer(("127.0.0.1",0),Completion) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                plan={"requests":[dict(id="a",at_ns=0,prompt_ids=[31,32],output_tokens=2),
                                  dict(id="b",at_ns=150000,prompt_ids=[31,32],output_tokens=2)]}
                window=self.c.collect_workload(server.server_port,plan,"suite")
            finally:
                server.shutdown();thread.join()
        self.assertEqual(len(window["requests"]),2)
        for i,r in enumerate(window["requests"]):
            self.assertEqual(r["id"],"cmpl-suite-"+("a","b")[i]+"-0")
            self.assertEqual(r["chunks"][0][1],[5,6])
            self.assertEqual(len(r["chunks"]),1)
            self.assertLessEqual(r["issue_ns"],r["first_choice_ns"])
            self.assertLessEqual(r["first_choice_ns"],r["chunks"][0][0])
            self.assertLessEqual(r["chunks"][0][0],r["last_choice_ns"])
            self.assertLessEqual(r["last_choice_ns"],r["complete_ns"])
            self.assertLessEqual(r["complete_ns"],window["window_end_ns"])
        self.assertEqual(window["requests"][1]["scheduled_ns"]-window["window_start_ns"],150000)

    def test_missing_terminal_frame_usage_wrong_ids_and_tokens_rejected(self):
        rid="cmpl-suite-a"
        good={"id":rid,"choices":[{"index":0,"token_ids":[5,6]}]}
        usage={"id":rid,"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":2}}
        for frames in ([good,usage], [good,"[DONE]"], [dict(good,id="cmpl-other"),usage,"[DONE]"],
                       [dict(good,choices=[{"index":0,"token_ids":[5]}]),usage,"[DONE]"]):
            parts=[(i+10,x) for i,x in enumerate(frames)]
            with self.subTest(frames=frames),self.assertRaises(ValueError):
                self.c.reduce_frames(parts,rid,[31,32],2)

    def test_bad_plan_cannot_launch_duplicate_ids_or_short_or_out_of_vocab_requests(self):
        for change in ({"at_ns":-1},{"id":"a/b"},{"output_tokens":1},{"prompt_ids":[999999]}):
            row=dict(id="a",at_ns=0,prompt_ids=[1,2],output_tokens=2)
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.c.check_plan({"requests":[dict(row,**change)]},128)
        row=dict(id="a",at_ns=0,prompt_ids=[1,2],output_tokens=2)
        with self.assertRaises(ValueError): self.c.check_plan({"requests":[row,row]},128)
