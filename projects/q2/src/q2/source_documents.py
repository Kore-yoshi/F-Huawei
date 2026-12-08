"""可选提取原题和数据说明。只保留原文字面内容，不据此替换计算规则。"""
from __future__ import annotations
import shutil,subprocess,zipfile
from xml.etree import ElementTree as ET
from . import runtime as rt
from .common import write_json


def read_all():
    target=rt.OUT/'audit';target.mkdir(parents=True,exist_ok=True);status={}
    doc=rt.SOURCE_DOCS/'算力约束下提升大语言模型能力的资源配置建模.docx'
    if doc.exists():
        with zipfile.ZipFile(doc) as z:root=ET.fromstring(z.read('word/document.xml'))
        ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
        text='\n'.join(''.join(x.text or '' for x in p.findall('.//w:t',ns)) for p in root.findall('.//w:p',ns))
        (target/'problem_docx_extracted.txt').write_text(text,encoding='utf8');status['docx']='extracted'
    else:status['docx']='missing; not extracted in this run'
    pdf=rt.SOURCE_DOCS/'数据说明.pdf'
    if pdf.exists():
        command=shutil.which('pdftotext')
        if command:
            proc=subprocess.run([command,'-layout','-enc','UTF-8',str(pdf),'-'],capture_output=True,check=True)
            text=proc.stdout.decode('utf8',errors='replace')
        else:
            try:from pypdf import PdfReader
            except ImportError as exc:raise ImportError('提取PDF需pdftotext或pypdf；或先将可选PDF移出source_documents。') from exc
            text='\n'.join(f'===== PAGE {i+1} =====\n{p.extract_text() or ""}' for i,p in enumerate(PdfReader(pdf).pages))
        (target/'data_description_pdf_extracted.txt').write_text(text,encoding='utf8');status['pdf']='extracted'
    else:status['pdf']='missing; not extracted in this run'
    write_json(target/'source_document_extraction_status.json',status);return status
