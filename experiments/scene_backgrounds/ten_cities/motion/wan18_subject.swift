import Foundation
import Vision
import CoreImage
import CoreGraphics
import ImageIO
let ctx = CIContext(options:[.useSoftwareRenderer:true])
for file in CommandLine.arguments.dropFirst() {
    let url = URL(fileURLWithPath:file)
    let target = URL(fileURLWithPath: url.lastPathComponent)
    precondition(target.resolvingSymlinksInPath() != url.resolvingSymlinksInPath())
    let src = CGImageSourceCreateWithURL(url as CFURL,nil)!
    let image = CGImageSourceCreateImageAtIndex(src,0,nil)!
    let request = VNGeneratePersonSegmentationRequest()
    request.qualityLevel = .accurate
    request.outputPixelFormat = kCVPixelFormatType_OneComponent8
    try VNImageRequestHandler(cgImage:image,options:[:]).perform([request])
    let mask = CIImage(cvPixelBuffer:request.results!.first!.pixelBuffer)
    try ctx.writePNGRepresentation(of:mask,to:target,format:.L8,colorSpace:CGColorSpaceCreateDeviceGray())
}
