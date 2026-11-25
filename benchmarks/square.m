#include <math.h>
#include <string.h>
#include <stdlib.h>
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#import <IOSurface/IOSurface.h>

static int compareDouble(const void *left, const void *right) {
    double a = *(const double *)left, b = *(const double *)right;
    return (a > b) - (a < b);
}

static mach_timebase_info_data_t g_tb;
static double ticksToMs(uint64_t t) { return (double)t * g_tb.numer / g_tb.denom / 1e6; }

static NSData *buildWeightBlob(int ch) {
    NSUInteger wsize = (NSUInteger)ch * ch * 2;
    NSUInteger total = 64 + 64 + wsize;
    uint8_t *buf = calloc(total, 1);
    buf[0] = 0x01; buf[4] = 0x02;
    uint8_t *chunk = buf + 64;
    chunk[0]=0xEF; chunk[1]=0xBE; chunk[2]=0xAD; chunk[3]=0xDE;
    chunk[4] = 0x01;
    uint64_t payloadSize = wsize, payloadOffset = 128;
    memcpy(chunk + 8, &payloadSize, sizeof(payloadSize));
    memcpy(chunk + 16, &payloadOffset, sizeof(payloadOffset));
    uint16_t *fp16 = (uint16_t*)(chunk + 64);
    for (NSUInteger j = 0; j < (NSUInteger)ch * ch; j++)
        fp16[j] = (arc4random() & 0x03FF) | 0x2000;
    return [NSData dataWithBytesNoCopy:buf length:total freeWhenDone:YES];
}

static NSString *genMIL(int ch, int sp) {
    NSMutableString *m = [NSMutableString string];
    [m appendString:@"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\n"];
    [m appendFormat:@"    func main<ios18>(tensor<fp32, [1, %d, 1, %d]> x) {\n", ch, sp];
    [m appendString:
        @"        string c_pad_type = const()[name = string(\"c_pad_type\"), val = string(\"valid\")];\n"
        @"        tensor<int32, [2]> c_strides = const()[name = string(\"c_strides\"), val = tensor<int32, [2]>([1, 1])];\n"
        @"        tensor<int32, [4]> c_pad = const()[name = string(\"c_pad\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
        @"        tensor<int32, [2]> c_dilations = const()[name = string(\"c_dilations\"), val = tensor<int32, [2]>([1, 1])];\n"
        @"        int32 c_groups = const()[name = string(\"c_groups\"), val = int32(1)];\n"
        @"        string to_fp16 = const()[name = string(\"to_fp16\"), val = string(\"fp16\")];\n"];
    [m appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> x16 = cast(dtype = to_fp16, x = x)[name = string(\"cast_in\")];\n", ch, sp];
    [m appendFormat:@"        tensor<fp16, [%d, %d, 1, 1]> W = const()[name = string(\"W\"), val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(64)))];\n", ch, ch, ch, ch];
    [m appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> y16 = conv(dilations = c_dilations, groups = c_groups, pad = c_pad, pad_type = c_pad_type, strides = c_strides, weight = W, x = x16)[name = string(\"conv\")];\n", ch, sp];
    [m appendString:@"        string to_fp32 = const()[name = string(\"to_fp32\"), val = string(\"fp32\")];\n"];
    [m appendFormat:@"        tensor<fp32, [1, %d, 1, %d]> y = cast(dtype = to_fp32, x = y16)[name = string(\"cast_out\")];\n", ch, sp];
    [m appendString:@"    } -> (y);\n}\n"];
    return m;
}

static BOOL checkCPU(IOSurfaceRef output, NSData *weights, int ch, int sp) {
    const uint16_t *bits = (const uint16_t *)((const uint8_t *)weights.bytes + 128);
    double maxError = 0;
    NSUInteger mismatches = 0;
    if (IOSurfaceLock(output, kIOSurfaceLockReadOnly, NULL) != 0) return NO;
    const float *actual = IOSurfaceGetBaseAddress(output);
    for (int row = 0; row < ch; row++) {
        double sum = 0;
        for (int col = 0; col < ch; col++) {
            _Float16 weight;
            memcpy(&weight, &bits[row * ch + col], sizeof(weight));
            sum += (double)weight * (1 + col % 4);
        }
        for (int pos = 0; pos < sp; pos++) {
            double expected = (double)(_Float16)(sum * (1 + pos % 4));
            double error = fabs(actual[row * sp + pos] - expected);
            if (!isfinite(error) || error > 0.002 * fabs(expected)) mismatches++;
            if (error > maxError) maxError = error;
        }
    }
    IOSurfaceUnlock(output, kIOSurfaceLockReadOnly, NULL);
    printf("CPU check: %lu/%d mismatches, max absolute error %.6g\n",
           (unsigned long)mismatches, ch * sp, maxError);
    return mismatches == 0;
}

double benchInMem(int ch, int sp, BOOL validate) {
    @autoreleasepool {
        NSError *e = nil;
        NSData *milData = [[genMIL(ch, sp) dataUsingEncoding:NSUTF8StringEncoding] copy];
        NSData *wb = buildWeightBlob(ch);

        Class Desc = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        Class IMM = NSClassFromString(@"_ANEInMemoryModel");
        Class AR = NSClassFromString(@"_ANERequest");
        Class AIO = NSClassFromString(@"_ANEIOSurfaceObject");

        NSDictionary *wdict = @{
            @"@model_path/weights/weight.bin": @{@"offset": @0, @"data": wb}
        };
        id desc = ((id(*)(Class,SEL,id,id,id))objc_msgSend)(
            Desc, @selector(modelWithMILText:weights:optionsPlist:),
            milData, wdict, nil);
        if (!desc) return -2;
        id model = ((id(*)(Class,SEL,id))objc_msgSend)(IMM, @selector(inMemoryModelWithDescriptor:), desc);
        if (!model) return -3;

        id hexId = ((id(*)(id,SEL))objc_msgSend)(model, @selector(hexStringIdentifier));
        NSString *tmpDir = [NSTemporaryDirectory() stringByAppendingPathComponent:hexId];
        NSFileManager *fm = [NSFileManager defaultManager];
        [fm createDirectoryAtPath:[tmpDir stringByAppendingPathComponent:@"weights"]
            withIntermediateDirectories:YES attributes:nil error:nil];
        [milData writeToFile:[tmpDir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        [wb writeToFile:[tmpDir stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];

        BOOL ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
            model, @selector(compileWithQoS:options:error:), 21, @{}, &e);
        if (!ok) {
            NSLog(@"Compilation failed for %d channels, %d positions: %@", ch, sp, e);
            [fm removeItemAtPath:tmpDir error:nil];
            return -4;
        }

        ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
            model, @selector(loadWithQoS:options:error:), 21, @{}, &e);
        if (!ok) {
            NSLog(@"Loading failed for %d channels, %d positions: %@", ch, sp, e);
            [fm removeItemAtPath:tmpDir error:nil];
            return -5;
        }

        NSUInteger bytes = ch * sp * 4;
        IOSurfaceRef ioIn = IOSurfaceCreate((__bridge CFDictionaryRef)@{
            (id)kIOSurfaceWidth:@(bytes),(id)kIOSurfaceHeight:@1,
            (id)kIOSurfaceBytesPerElement:@1,(id)kIOSurfaceBytesPerRow:@(bytes),
            (id)kIOSurfaceAllocSize:@(bytes),(id)kIOSurfacePixelFormat:@0});
        IOSurfaceRef ioOut = IOSurfaceCreate((__bridge CFDictionaryRef)@{
            (id)kIOSurfaceWidth:@(bytes),(id)kIOSurfaceHeight:@1,
            (id)kIOSurfaceBytesPerElement:@1,(id)kIOSurfaceBytesPerRow:@(bytes),
            (id)kIOSurfaceAllocSize:@(bytes),(id)kIOSurfacePixelFormat:@0});
        if (validate) {
            IOSurfaceLock(ioIn, 0, NULL);
            float *input = IOSurfaceGetBaseAddress(ioIn);
            for (int col = 0; col < ch; col++)
                for (int pos = 0; pos < sp; pos++)
                    input[col * sp + pos] = (1 + col % 4) * (1 + pos % 4);
            IOSurfaceUnlock(ioIn, 0, NULL);
        }
        id wIn = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(AIO, @selector(objectWithIOSurface:), ioIn);
        id wOut = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(AIO, @selector(objectWithIOSurface:), ioOut);
        id req = ((id(*)(Class,SEL,id,id,id,id,id,id,id))objc_msgSend)(AR,
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
            @[wIn], @[@0], @[wOut], @[@0], nil, nil, @0);

        enum { warmups = 5, samples = 100 };
        double timings[samples];
        double ms = -6;
        for (int i = -warmups; i < samples; i++) {
            uint64_t start = mach_absolute_time();
            BOOL evaluated = ((BOOL(*)(id,SEL,unsigned int,id,id,NSError**))objc_msgSend)(
                model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, req, &e);
            double elapsed = ticksToMs(mach_absolute_time() - start);
            if (!evaluated) {
                NSLog(@"Evaluation failed for %d channels, %d positions: %@", ch, sp, e);
                break;
            }
            if (i >= 0) timings[i] = elapsed;
            if (i == samples - 1) {
                qsort(timings, samples, sizeof(double), compareDouble);
                ms = (timings[samples / 2 - 1] + timings[samples / 2]) / 2;
            }
        }

        if (validate && ms > 0 && !checkCPU(ioOut, wb, ch, sp)) ms = -7;

        ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(model, @selector(unloadWithQoS:error:), 21, &e);
        CFRelease(ioIn); CFRelease(ioOut);
        [fm removeItemAtPath:tmpDir error:nil];
        return ms;
    }
}

int main(int argc, char **argv) {
    const int sizes[] = {2048, 2176, 2240, 2304, 2560, 3072, 4096};
    const size_t sizeCount = sizeof(sizes) / sizeof(sizes[0]);
    int pairedSizes[2];
    const int *selected = sizes;
    size_t count = sizeCount;
    if (argc == 2 && strcmp(argv[1], "ascending") == 0) {
        pairedSizes[0] = 2048;
        pairedSizes[1] = 2176;
    } else if (argc == 2 && strcmp(argv[1], "descending") == 0) {
        pairedSizes[0] = 2176;
        pairedSizes[1] = 2048;
    } else if (argc != 1) {
        fprintf(stderr, "Usage: %s [ascending|descending]\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (argc == 2) {
        selected = pairedSizes;
        count = 2;
    }

    mach_timebase_info(&g_tb);
    dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);

    if (benchInMem(256, 64, YES) <= 0) return EXIT_FAILURE;

    printf("=== Square Matrix Multiply via ANE 1x1 Convolution ===\n\n");
    printf("%-12s %8s %10s %8s\n", "Config", "WS (MiB)", "median ms", "TFLOPS");
    printf("---------------------------------------------\n");

    int status = EXIT_SUCCESS;
    for (size_t i = 0; i < count; i++) {
        int ch = selected[i], sp = selected[i];
        double working_set_mib = (double)ch*ch*6/1024/1024;
        double gf = 2.0*ch*ch*sp/1e9;
        double ms = benchInMem(ch, sp, NO);
        double tflops = (ms > 0) ? gf/ms : 0;
        if (ms > 0)
            printf("%4dch x%2dsp %7.1f  %8.3f ms %7.2f\n", ch, sp, working_set_mib, ms, tflops);
        else {
            status = EXIT_FAILURE;
            printf("%4dch x%2dsp %7.1f  FAIL(%.0f)\n", ch, sp, working_set_mib, ms);
        }
    }
    return status;
}
