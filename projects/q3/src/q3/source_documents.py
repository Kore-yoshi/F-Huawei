"""可选提取用户补回的原规范和题面；缺文档不伪造原文。"""
import json
import shutil
import subprocess
import zipfile
from xml.etree import ElementTree as ET
from . import common as c

def extract_documents():
    result={}
    for name in c.DOC_FILES:
        p=c.DOCUMENT_DIR/name
        if not p.is_file():
            result[name]={'status':'missing_optional' if not c.REQUIRE_DOCUMENTS else 'missing_required'}
            if c.REQUIRE_DOCUMENTS:raise FileNotFoundError(p)
            continue
        if p.suffix=='.docx':
            with zipfile.ZipFile(p) as z:tree=ET.fromstring(z.read('word/document.xml'))
            ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
            tags={'{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t','{http://schemas.openxmlformats.org/officeDocument/2006/math}t'}
            lines=[''.join(t.text or '' for t in para.iter() if t.tag in tags) for para in tree.findall('.//w:p',ns)]
            text='\n'.join(t for t in lines if t.strip());dest='problem_docx_extracted.txt'
        elif p.suffix=='.pdf':
            if shutil.which('pdftotext'):
                proc=subprocess.run([shutil.which('pdftotext'),'-layout','-enc','UTF-8',str(p),'-'],capture_output=True,check=True)
                text=proc.stdout.decode('utf8',errors='replace')
            else:
                from pypdf import PdfReader
                text='\n'.join(page.extract_text() or '' for page in PdfReader(p).pages)
            dest='data_description_pdf_extracted.txt'
        else:
            text=p.read_text(encoding='utf8-sig');dest='q3_spec_original.md'
        (c.OUT/'audit'/dest).write_text(text,encoding='utf8')
        result[name]=dict(status='extracted',characters=len(text),sha256=c.sha256(p),output=dest)
    c.save_json(c.OUT/'audit/source_document_status.json',result)
    return result
