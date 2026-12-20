"""Render one print-size vector figure from the released CSVs, using Lato TrueType."""
import argparse
import csv
from pathlib import Path
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

W, H = 468., 196.
INK, NAVY, TEAL, RUST = '#122B3C', '#324D68', '#00736F', '#AE4419'
MUTED, GRID, AXIS = '#405A69', '#D6DFE3', '#8295A0'
BLUE_FILL, AQUA_FILL = '#ADBFD5', '#74C9BC'


def rows(f):
    with f.open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


def render(data, out, fonts):
    table = rows(data/'figure-data.csv')
    crossings = rows(data/'crossings.csv')
    d = {int(r['snr_db']): r for r in rows(data/'decisions.csv')}
    for font, style in [('Reg','Regular'),('Bold','Bold'),('Heavy','Heavy')]:
        pdfmetrics.registerFont(TTFont(font,str(fonts/('Lato-'+style+'.ttf'))))
    c = Canvas(str(out),pagesize=(W,H),invariant=1,initialFontName='Reg')
    c.setTitle('AIS coverage and correct detection of an unreported source')
    c.setAuthor('NV014 simulation study')
    c.setSubject('64 seeds, 5 percent calibration false-alarm rate, synthetic directional power maps')
    c.setLineJoin(1)
    c.setLineCap(0)

    def text(x, y, string, size=8, font='Reg', color=INK, anchor='left'):
        width=pdfmetrics.stringWidth(string,font,size)
        x=x-{'right':width,'center':width/2,'left':0}[anchor]
        c.setFont(font,size)
        c.setFillColor(HexColor(color))
        c.drawString(x,H-y,string)

    def line(points,color,width=0.55,dash=()):
        c.setDash(dash)
        c.setLineWidth(width)
        c.setStrokeColor(HexColor(color))
        p=c.beginPath()
        p.moveTo(points[0][0],H-points[0][1])
        for x,y in points[1:]:
            p.lineTo(x,H-y)
        c.drawPath(p)
        c.setDash()

    def band(points,color,alpha):
        c.saveState()
        c.setFillColor(HexColor(color))
        c.setFillAlpha(alpha)
        p=c.beginPath()
        p.moveTo(points[0][0],H-points[0][1])
        for x,y in points[1:]:
            p.lineTo(x,H-y)
        p.close()
        c.drawPath(p,fill=1,stroke=0)
        c.restoreState()

    def dot(x,y,r,face,edge,width=1):
        c.setFillColor(HexColor(face))
        c.setStrokeColor(HexColor(edge))
        c.setLineWidth(width)
        c.circle(x,H-y,r,fill=1,stroke=1)

    def key(x, caption, fg, bg, dash):
        band([(x,5.8),(x+19,5.8),(x+19,13.2),(x,13.2)],bg,.5)
        line([(x,9.5),(x+19,9.5)],fg,1.45,dash)
        text(x+23.5,12.1,caption,8.3,'Bold',INK)

    text(1,12.6,'Detecting the unreported source',10.7,'Heavy')
    key(191,'Acoustics only', NAVY, BLUE_FILL, [4,2])
    key(286,'Acoustics + AIS', TEAL,AQUA_FILL, [])
    dot(393,9.5,2.7,'#FFFFFF',INK,1.3)
    text(400,12.1,'Equal at 0%',8.3,'Bold')
    line([(1,20),(467,20)],AXIS,.55)
    c.saveState()
    c.translate(8.4,H-94)
    c.rotate(90)
    c.setFont('Bold',8.8)
    c.setFillColor(HexColor(INK))
    c.drawCentredString(0,0,'Correct detections (%)')
    c.restoreState()

    for j,(snr,ymax,ymin,ticks) in enumerate([
            (-6,2,0,[0,.5,1,1.5,2]), (0,50,0,[0,10,20,30,40,50]),
            (6,92,80,[80,84,88,92])]):
        dat = [r for r in table if int(r['snr_db'])==snr]
        assert [int(r['coverage_pct']) for r in dat]==list(range(0,101,5))
        name = ['−6 dB SNR','0 dB SNR','+6 dB SNR'][j]
        x0=[37.,185.,333.][j]
        x1=x0+125.
        y0,y1=140.,47.
        def X(v): return x0 + (x1-x0)*float(v)/100
        def Y(v): return y0 - (y0-y1)*(float(v)-ymin)/(ymax-ymin)
        def point(r,k): return (X(r['coverage_pct']),Y(r[k]))
        text((x0+x1)/2,34.2,name,9.6,'Heavy',INK,'center')
        for y in ticks:
            label=f'{y:.1f}' if snr==-6 else str(y)
            text(x0-6,Y(y)+2.55,label,7.65,'Reg',MUTED,'right')
            line([(x0-1,Y(y)),(x1+1,Y(y))],GRID,.52)
        for x in (0,25,50,75,100):
            line([(X(x),145),(X(x),147.65)],AXIS,.62)
            text(X(x),157,str(x),7.8,'Reg',MUTED,'center')
        line([(x0,145),(x1,145)],AXIS,.62)
        for arm,fill in [('audio',BLUE_FILL),('fused',AQUA_FILL)]:
            vals = [point(r,arm+'_p05_pct') for r in dat] + [point(r,arm+'_p95_pct') for r in dat[::-1]]
            assert all(40<=p[1]<145 for p in vals)
            band(vals,fill,.53)
        line([point(r,'fused_pct') for r in dat],TEAL,1.7)
        line([point(r,'audio_pct') for r in dat],NAVY,1.35,[4,2.5])
        for r in crossings:
            if int(r['snr_db'])==snr:
                dot(*point(r,'detection_pct'),2.6,'#FFFFFF',INK,1.2)
        if snr==0:
            first=int(d[snr]['first_sustained_5pp_pct'])
            pt=next(r for r in dat if int(r['coverage_pct'])==first)
            a,b=point(pt,'fused_pct')
            c.setFillColor(HexColor('#FFFFFF'))
            c.rect(x0+3, H-87, 65, 32, fill=1,stroke=0)
            line([(a,b),(a-11,90),(x0+7,90)],RUST,.75)
            dot(a,b,3.05,RUST,'#FFFFFF',.95)
            text(x0+7,63.5,f'{first}% coverage',8.8,'Heavy',RUST)
            text(x0+7,74.4,'First to meet the',8,'Bold',RUST)
            text(x0+7,84.3,'five-point criterion',8,'Bold',RUST)
        if snr==-6:
            c.setFillColor(HexColor('#FFFFFF'))
            c.rect(x0+4,H-84,62,23,fill=1,stroke=0)
            text(x0+8,70,'At full coverage,',8,'Reg',MUTED)
            text(x0+8,80.3,f"{float(dat[-1]['fused_pct']):.1f}% detected",8.2,'Bold',TEAL)
        if snr==6:
            text(x0+5,126,'At full coverage,',8,'Reg',MUTED)
            text(x0+5,136.3,f"{-float(dat[-1]['gain_pp']):.1f} points lower",8.2,'Bold',TEAL)

    text(W/2,171,'AIS coverage (probability of receiving a vessel report, %)',8.7,'Bold',INK,'center')
    text(W/2,187.6,'Simulated data. False alarms fixed at 5% in calibration. Bands span the 5th–95th percentiles across 64 seeds. Vertical scales differ.',
         7.85,'Reg',MUTED,'center')
    c.showPage()
    c.save()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('pdf',type=Path)
    p.add_argument('--fonts',type=Path,default=Path('/usr/share/fonts/truetype/lato'))
    args=p.parse_args()
    render(args.data,args.pdf,args.fonts)
