const { chromium } = require('playwright');
(async () => {
  const [, , src, out] = process.argv;
  const b = await chromium.launch(), p = await b.newPage();
  await p.goto('file://' + src, { waitUntil: 'networkidle' });
  await p.pdf({ path: out, format: 'A4', printBackground: true, displayHeaderFooter: true, headerTemplate: '<span></span>', footerTemplate: '<div style="font-size:8px;width:100%;text-align:center;color:#888"><span class="pageNumber"></span> / <span class="totalPages"></span></div>', margin: { top: '16mm', bottom: '17mm', left: '14mm', right: '14mm' } });
  await b.close();
})();
