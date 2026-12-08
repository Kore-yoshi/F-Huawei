"""本地原文查看器：仅绑定 127.0.0.1；导入模块不会启动服务。"""
from __future__ import annotations
import argparse
import html
import json
import lzma
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse
from . import runtime as rt
from .io_utils import filespec


def write_review_readme() -> None:
    text='''# 人工复核说明

先运行 `python scripts/serve_review.py`，再在浏览器打开 `http://127.0.0.1:8765`。
按 `review_locators.csv` 中的来源编号和行号打开 `/record?tag=A1&line=1`。
查看器只显示 id、路径、content，不显示 Q 或质量指标。

`blind_review_template.csv` 是等待两位审阅者分别填写的空表，不是已经完成人工检验的结果。
表内有随机 / high_J / high_D 抽样层标签；严格盲审时，协调者应先为审阅者隐藏这些选择来源。
A1 含 content；A2/A3 新增记录不含 content，无法只凭这个数据包恢复扩展新增原文。
A18 属于另一个样本文本集合，不能在没有可验证对应关系时替代这些缺失原文。
不要把原模板覆写为单一审阅者的评分；另存各自版本并保留文档编号、领域与来源定位。
'''
    (rt.OUTPUT/'review').mkdir(parents=True,exist_ok=True)
    (rt.OUTPUT/'review/README.md').write_text(text,encoding='utf-8')


def handler(files):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url=urlparse(self.path)
            if url.path!='/record':
                body='<h1>问题一原文查看器</h1><p>示例：/record?tag=A1&amp;line=1。仅显示原文定位，不显示模型评分。</p>'
            else:
                query=parse_qs(url.query);tag=query.get('tag',[''])[0]
                try:line=int(query.get('line',['0'])[0])
                except ValueError:
                    self.send_error(400,'line must be an integer');return
                if tag not in files or line<1:
                    self.send_error(400,'invalid tag or line');return
                if not files[tag].is_file():
                    self.send_error(404,'original source file is not available');return
                obj=None
                try:
                    with lzma.open(files[tag],'rt',encoding='utf-8') as stream:
                        for number, text in enumerate(stream,1):
                            if number==line:
                                obj=json.loads(text);break
                except (OSError,json.JSONDecodeError):
                    self.send_error(500,'failed to read source record');return
                if obj is None:
                    self.send_error(404,'line outside source file');return
                payload={k:obj[k] for k in ('id','_source_path','sub_path','content') if k in obj}
                note='' if obj.get('content') else '<p>该来源记录不含原文 content，不能据此完成人工文本评分。</p>'
                body=f'<h2>{html.escape(tag)} 第 {line} 行</h2>'+note+'<pre>'+html.escape(json.dumps(payload,ensure_ascii=False,indent=2))+'</pre>'
            data=('<!doctype html><meta charset="utf-8">'+body).encode('utf-8')
            self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8')
            self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    return Handler


def main(argv=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir');parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args(argv)
    if not 1<=args.port<=65535:parser.error('port 必须在 1–65535 之间')
    rt.configure(data_dir=args.data_dir)
    paths=filespec();files={tag:paths[tag] for tag in ('A1','A2','A3')}
    if not any(p.is_file() for p in files.values()):
        parser.error('未找到 A1/A2/A3。请补齐原始文件，不能从已评分结果重建原文。')
    server=HTTPServer(('127.0.0.1',args.port),handler(files))
    print(f'本地查看器：http://127.0.0.1:{args.port}；Ctrl+C 结束。')
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
    return 0


if __name__=='__main__':
    raise SystemExit(main())
