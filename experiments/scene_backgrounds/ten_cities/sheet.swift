import AppKit

let dir = URL(fileURLWithPath: CommandLine.arguments[1])
let names = ["London   /   Tower Bridge","Prague   /   Charles Bridge","Budapest   /   Chain Bridge","Porto   /   Ribeira","Edinburgh   /   Princes Street","Paris   /   Place de la Concorde","London   /   Trafalgar Square","Vienna   /   State Opera","Lisbon   /   São Pedro de Alcântara","Berlin   /   Brandenburg Gate"]
let w = 720, h = 405, gap = 16, bar = 48
let width = 2*w+gap*3, height = 5*(h+bar+gap)+gap
let canvas = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: width, pixelsHigh: height, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: canvas)
NSGraphicsContext.current!.imageInterpolation = .high
NSColor(srgbRed: 0.05, green: 0.08, blue: 0.12, alpha: 1).setFill()
NSRect(x:0,y:0,width:width,height:height).fill()
for (i,name) in names.enumerated() {
    let x = gap+(i%2)*(w+gap), y = height-(1+i/2)*(h+bar+gap)
    let n = String(format:"%02d",i+1)
    let img = NSImage(contentsOf:dir.appendingPathComponent("C\(n)-000.png"))!
    img.draw(in: NSRect(x:x,y:y+bar,width:w,height:h))
    (n as NSString).draw(at:NSPoint(x:x+4,y:y+10),withAttributes:[.font:NSFont.monospacedDigitSystemFont(ofSize:21,weight:.bold),.foregroundColor:NSColor(srgbRed:0.98,green:0.73,blue:0.43,alpha:1)])
    (name as NSString).draw(at:NSPoint(x:x+52,y:y+9),withAttributes:[.font:NSFont.systemFont(ofSize:23,weight:.medium),.foregroundColor:NSColor.white])
}
try canvas.representation(using:.jpeg,properties:[.compressionFactor:0.94])!.write(to:dir.appendingPathComponent("overview.jpg"))
