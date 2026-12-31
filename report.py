from pathlib import Path
import csv,base64
import numpy as np
from sklearn.metrics import confusion_matrix,classification_report
def rows(n):
    with open('results/'+n+'.csv',encoding='utf8') as f:return list(csv.DictReader(f))
def pct(x):return f'{float(x)*100:.2f}%'.replace('.',',')
def table(head,data):
    return '<table><thead><tr>'+''.join('<th>'+h+'</th>' for h in head.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in data)+'</tbody></table>'
def img(path):
    return '<img width="100%" alt="Mẫu phân vùng" src="data:image/png;base64,'+base64.b64encode(Path(path).read_bytes()).decode()+'">'
s="""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Nhận diện cỏ dại | Trần Đức Thịnh</title>
<style>body{font:17px/1.55 Arial;color:#18362e;margin:4% auto;max-width:1060px;padding:0 3%}h1{font-size:2.35em;line-height:1.15}h2{margin-top:2em;border-top:2px solid #237955;padding-top:16px}table{width:100%;border-collapse:collapse;font-size:.92em;font-variant-numeric:tabular-nums}td,th{padding:9px;text-align:right;border-bottom:1px solid #cfdcd0}th{background:#154c39;color:white}td:first-child,th:first-child{text-align:left}tr:nth-child(even),aside{background:#edf6ef}aside{padding:1em}a{color:#11654c}figure{margin:0}section{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}small{color:#537468}@media print{body{font-size:11pt}table,section,aside,tr{break-inside:avoid}h2,h3{break-after:avoid}th{color:#173b2f}}@media(max-width:640px){table{display:block;overflow:auto}}</style>
<small>PHYSICAL AI LAB &nbsp; / &nbsp; TRẦN ĐỨC THỊNH &nbsp; / &nbsp; 31.12.2026</small>
<h1>Nhận diện và định vị cỏ dại cho xe và UAV</h1>
<aside><b>Đề xuất ưu tiên ảnh ruộng lạc Việt Nam.</b> Thêm thông tin lân cận giúp IoU cỏ tăng từ 12,50% lên 24,37%, nhưng mô hình vẫn bỏ sót gần ba phần tư pixel cỏ. Với xe, cần kiểm tra thêm điểm đích vì 329 trong 1.410 tâm khung thật lệch điểm sinh trưởng hơn 10 pixel.</aside>
<h2>1. Bảy bộ dữ liệu trả lời những câu hỏi nào?</h2>
<p>Đã huấn luyện trên năm bộ ảnh, phân tích nhãn trên một bộ và khảo sát thông tin một bộ UAV. Các kết quả sau là thử nghiệm CPU với mô hình cây quyết định và phép đo hình học. Chưa chạy YOLO hay thử trên xe thật.</p>"""
s+=table('Bộ dữ liệu|Quy mô kiểm tra|Nhãn và bối cảnh|Thao tác',[
['Ngô','5.998 ảnh','Ngô, bluegrass, Chenopodium album, Cirsium setosum, sedge','Phân loại 5 lớp'],
['Xà lách','795 ảnh','500 cây và 295 cỏ, Sơn Đông, cao 30 cm','Phân loại, thử chéo'],
['Củ cải','401 ảnh','201 cây và 200 cỏ, cắt từ 39 cảnh theo tác giả','Phân loại 2 lớp'],
['Peanut','400 ảnh','Ruộng lạc gần Đà Nẵng, 960 × 720','Phân vùng 3 lớp'],
['CWFID','60 ảnh','Cà rốt, cỏ và nền','Phân vùng 3 lớp'],
['SRD-YOLO','196 JSON','Ruộng ngô ngày và đêm','Đo sai số trên nhãn'],
['WeedyRice','734 mẫu theo tác giả','ĐBSCL, RGB và 4 kênh đa phổ, 3 vụ','Chỉ khảo sát']])
s+="""<h2>2. Phân loại ảnh đã cắt</h2><p>Đọc 7.194 tệp thay vì 7.200 như mô tả. Thư mục sedge có 1.198 ảnh thay vì 1.200. Loại 70 mẫu củ cải trùng ma trận RGB sau tiền xử lý, còn 181 cây và 150 cỏ. Tách ngẫu nhiên theo tỷ lệ lớp, seed 42, dành 20% để kiểm tra. Ảnh cắt từ cùng cảnh có thể nằm ở hai tập, vì vậy điểm cùng bộ có thể lạc quan.</p>
<p>ExtraTrees dùng 120 cây, 48 giá trị biểu đồ màu và 216 giá trị trung bình, độ lệch chuẩn RGB trên lưới 6 × 6 của ảnh 48 × 48. Mốc đa số luôn chọn lớp đông nhất ở tập học. Accuracy là tỷ lệ đúng, macro F1 là trung bình F1 của các lớp với trọng số bằng nhau.</p>"""
names={'corn':'Ngô','lettuce':'Xà lách','radish':'Củ cải'}
s+=table('Học → thử|Mô hình|Học|Thử|Accuracy|Macro F1',[[names[r['train']]+' → '+names[r['test']],{'trees':'ExtraTrees','majority':'Đa số'}[r['method']],r['n_train'],r['n_test'],pct(r['accuracy']),pct(r['macro_f1'])] for r in rows('classification')])
s+='<p><b>Kiểm tra chuyển bộ.</b> Dùng lại mô hình xà lách, coi củ cải là lớp cây trồng. Mô hình đúng 28/37 cây và 0/30 cỏ, thấp hơn cả mốc đa số. Toàn bộ ảnh xà lách là JPG và ảnh cỏ cùng bộ là PNG. Mô hình chỉ đọc pixel. Chưa tách được ảnh hưởng của nguồn ảnh, nền đất, loại cây hay định dạng.</p>'
for a,b in [('corn','corn'),('radish','radish'),('lettuce','lettuce'),('lettuce','radish')]:
    q=[r for r in rows('predictions') if r['source']==a and '/'+b+' weed datasets/' in r['path'].replace(chr(92),'/')]
    y=[r['label'] for r in q];z=[r['prediction'] for r in q];labels=sorted(set(y));cm=confusion_matrix(y,z,labels=labels)
    if a!=b:labels=['Cây trồng','Cỏ']
    s+=f'<h3>{names[a]} → {names[b]}</h3>'+table('Thật ↓ / dự đoán →|'+'|'.join(labels)+'|Recall',[[l,*row,pct(row[i]/sum(row))] for i,(l,row) in enumerate(zip(labels,cm))])
s+='<h2>3. Phân vùng từng pixel</h2><p>Lạc chia ngẫu nhiên 320/80 ảnh. CWFID giữ ảnh 28 ở tập học vì tệp chia gốc liệt kê ở cả hai tập, còn 40/20. Với mỗi bộ, giảm ảnh còn 160 × 120, dùng láng giềng gần nhất cho nhãn, lấy 400 pixel ngẫu nhiên mỗi ảnh học và đánh giá toàn bộ pixel thử. ExtraTrees 40 cây, tối thiểu 4 mẫu mỗi lá, seed 42. Sáu đặc trưng gồm RGB và RGB chuẩn hóa. Cấu hình 18 bổ sung trung bình và phương sai từng kênh trong cửa sổ 5 × 5 và 15 × 15.</p>'
stats=[];mat=''
for n,k in [('Lạc',''),('Cà rốt','cw_')]:
    for dim in ['6','18']:
        a=np.array([list(r.values())[2:] for r in rows(k+'pixel_test') if r['dim']==dim],int).sum(0).reshape(3,3)
        assert a.sum()==(80 if not k else 20)*160*120
        iou=a.diagonal()/(a.sum(0)+a.sum(1)-a.diagonal())
        stats.append([n,dim,*map(pct,iou),pct(a[2,2]/a[:,2].sum()),pct(a[2,2]/a[2].sum()),pct(a[1,2]/a[1].sum())])
        mat+=f'<h3>{n}, {dim} đặc trưng</h3>'+table('Thật ↓ / dự đoán →|Nền|Cây trồng|Cỏ',[[l,*r] for l,r in zip(['Nền','Cây trồng','Cỏ'],a)])
s+=table('Bộ|Đặc trưng|IoU nền|IoU cây|IoU cỏ|Precision cỏ|Recall cỏ|Cây nhầm cỏ',stats)
s+='<p>IoU là diện tích giao chia diện tích hợp. Precision là tỷ lệ đúng trong số pixel dự đoán cỏ. Recall là tỷ lệ tìm thấy trong số pixel cỏ thật. Cột cuối lấy số pixel cây bị nhận nhầm là cỏ chia tổng pixel cây. Các tỷ lệ gộp trên toàn tập thử, không phải tỷ lệ số cây.</p>'+mat
s+='<h3>Ví dụ từ tập kiểm tra ruộng lạc</h3><p>Đỏ là cỏ, xanh là lạc, đen là nền. Ảnh 0030 có 286 pixel cỏ. Mô hình nhận đúng 111, bỏ 135 vào nền và nhầm 40 thành lạc.</p>'
for i in ['0030','0025','0033']:
    s+='<section>'
    for path,title in [(f'samples/{i}.png','Ảnh '+i),(f'results/{i}_truth.png','Nhãn thu nhỏ'),(f'results/{i}_pred.png','Dự đoán 18 đặc trưng')]:
        s+='<figure>'+img(path)+'<figcaption>'+title+'</figcaption></figure>'
    s+='</section>'
s+='<small>Peanut Dataset © Thi Hoang Yen Tran và Tran Dang Khoa Phan, 2023. Ảnh thu nhỏ, nhãn và ảnh phái sinh theo <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>.</small>'
s+='<h2>4. Định vị điểm sinh trưởng bằng tâm khung</h2><p>Trong 196 tệp SRD-YOLO, lấy từng khung chữ nhật trừ ngô, ghép với điểm nhãn 1 liền sau khi điểm nằm trong khung và khung có diện tích dương. Loại 22 khung không thỏa điều kiện. Khoảng cách Euclid từ tâm tới điểm được tính theo pixel. Sai số tương đối chia cho đường chéo khung. P90 là phân vị 90%. Đây là phép đo trên nhãn, chưa đánh giá mạng phát hiện.</p>'
q=rows('points');assert len(q)==1410
stats=[]
for g in ['Tất cả','light','night']+sorted(set(r['label'] for r in q)):
    a=np.array([[r['error_px'],r['relative']] for r in q if g=='Tất cả' or g==r['label'] or g in r['file']],float)
    x=a[:,0];stats.append([g,len(x),*[f'{t:.2f}'.replace('.',',') for t in (x.mean(),np.median(x),np.percentile(x,90))],pct(np.median(a[:,1])),sum(x>10),pct((x>10).mean())])
s+=table('Nhóm|Cặp|TB (px)|Trung vị (px)|P90 (px)|Trung vị tương đối|Trên 10 px|Tỷ lệ',stats)
s+="""
<p>Hai độ phân giải 556 × 436 và 640 × 480 khiến khoảng cách pixel không tương đương khoảng cách thực. Mốc 10 px chỉ dùng để phân tích. Sai số đêm cao hơn có thể liên quan đến kích thước khung và thành phần loài. Cần kiểm tra thủ công quy tắc ghép và hiệu chuẩn trước khi quy đổi sang mm.</p>
<h2>5. Mức tương đồng với Việt Nam</h2>
<p>Nghiên cứu trên ruộng diêm mạch tại Hà Nội và Hưng Yên cung cấp đối chiếu theo tên khoa học. Sự hiện diện ở hai địa điểm chưa chứng minh mức phổ biến ở ruộng lạc, ngô hoặc lúa cả nước.</p>"""
s+=table('Nguồn|Nhãn|Đối chiếu ở Việt Nam|Cách sử dụng',[
['SRD-YOLO','Eleusine indica','Cỏ mần trầu','Trùng tên loài, 113 cặp'],
['SRD-YOLO','Eclipta prostrata','Cỏ nhọ nồi','Trùng tên loài, 65 cặp'],
['SRD-YOLO','Purslane','Có thể là rau sam, Portulaca oleracea','Cần xác minh loài'],
['Ngô và SRD-YOLO','Sedge','Nhóm cói, lác','Không tự gán Cyperus rotundus'],
['Peanut','Goose grass, nut grass','Ruộng gần Đà Nẵng','Các loài gộp chung một nhãn cỏ'],
['Xà lách, củ cải, CWFID','Weed','Không tách loài','Chỉ đánh giá theo nhóm'],
['WeedyRice','Lúa cỏ','Đồng bằng sông Cửu Long','Đối tượng riêng trên ruộng lúa']])
s+="""
<p>Chưa xác nhận tương ứng tại hai ruộng đối chiếu với bluegrass, Chenopodium album, Cirsium setosum, green bristlegrass hay edible amaranth. Thiếu xác nhận không có nghĩa là chúng vắng mặt tại Việt Nam.</p>
<h2>6. Thử nghiệm tiếp theo</h2>
<p><b>UAV.</b> Đã đọc thông tin gói WeedyRice-RGBMS-DB.zip (5.287.951.115 byte). Máy chủ trả HTTP 403 khi tải nên chưa có chỉ số thực nghiệm. Dữ liệu có RGB, xanh lục, đỏ, rìa đỏ và cận hồng ngoại cùng mặt nạ nhị phân. Đề xuất lần lượt giữ lại một vụ để thử, loại trừ thửa trùng và so sánh RGB với RGB cộng đa phổ trên cùng ảnh.</p>
<p><b>Xe.</b> Thu ảnh lạc theo thửa, ngày, chiều cao camera. Tách cả thửa trước khi cắt ảnh. So sánh U-Net với ExtraTrees, đo đồng thời IoU cỏ và tỷ lệ nhầm cây. Lấy mẫu gán điểm sinh trưởng độc lập, đo P90 theo mm sau hiệu chuẩn. Chưa có căn cứ vận hành tự động.</p>
<h2>7. Câu hỏi khi trình bày</h2>
<p><b>Tại sao không chọn bộ có điểm cao nhất?</b> Các bài toán khác nhau. Ảnh xà lách đã cắt không cho vị trí, còn điểm thử chéo cho thấy mô hình không nhận ra cỏ trên bộ khác.</p>
<p><b>Đã chứng minh mô hình nào tốt nhất chưa?</b> Mỗi cấu hình mới chạy một lần với seed 42. Chưa đo độ dao động theo lần chia hoặc thử ở ruộng độc lập. Mục tiêu là có mốc so sánh và phát hiện lỗi.</p>
<p><b>Phần đóng góp độc lập là gì?</b> Kiểm tra số tệp, lọc ảnh trùng, phát hiện ảnh 28 bị lặp giữa hai tập CWFID, đo khả năng chuyển bộ, thử thêm ngữ cảnh và định lượng sai số tâm khung.</p>
<h2>Nguồn và dữ liệu kiểm chứng</h2><ul>"""
for url,l in [('github.com/zhangchuanyin/weed-datasets','Zhang, ba bộ ảnh phân loại'),('github.com/ptdkhoa/Peanut-dataset','Tran và Phan (2023), Dense Multi-Scale Convolutional Network for Plant Segmentation'),('github.com/cwfid/dataset','Haug và Ostermann (2015), CWFID'),('github.com/guhnb/SRD-YOLO','SRD-YOLO, nhãn ruộng ngô'),('doi.org/10.12911/22998993/199731','Nghiên cứu cỏ trên ruộng diêm mạch tại Việt Nam (2025)'),('data.mendeley.com/datasets/vt4s83pxx6/1','WeedyRice-RGBMS-DB, phiên bản 1')]:
    s+=f'<li><a href="https://{url}">{l}</a></li>'
s+='</ul><p>Thư mục results kèm mã nguồn chứa dự đoán, ma trận theo ảnh và tọa độ từng cặp. Chạy python report.py để dựng lại báo cáo từ kết quả đã lưu.</p></html>'
Path('BaoCaoCoDai.html').write_text(s,encoding='utf8')
