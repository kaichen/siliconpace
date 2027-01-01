#include "common.metal"

inline float q3k_scale(device const uchar* block,uint group) {
    const uint lo=block[96+(group&7)]>>(4*(group>>3));
    const uint hi=block[104+(group&3)]>>(2*(group>>2));
    return float(*reinterpret_cast<device const half*>(block+108))*float(int((lo&15)|((hi&3)<<4))-32);
}
inline int q3k_code(device const uchar* block,uint j) {
    const uint bit=j>>5;
    const uint lo=(block[32+32*(j>>7)+(j&31)]>>(2*(bit&3)))&3;
    return int(lo)-((block[j&31]&(1u<<bit)) ? 0 : 4);
}
inline float4 q3k_values4(device const uchar* block,uint j,float scale) {
    const uint bit=j>>5;
    const auto lo=uchar4(*reinterpret_cast<device const packed_uchar4*>(block+32+32*(j>>7)+(j&31)));
    const auto hi=uchar4(*reinterpret_cast<device const packed_uchar4*>(block+(j&31)));
    return scale*float4(int4((lo>>(2*(bit&3)))&uchar4(3))-select(int4(4),int4(0),(hi&uchar4(1u<<bit))!=uchar4(0)));
}

inline float weight_at(device const uchar* row, uint index, uint type) {
    if (type == 0) return reinterpret_cast<device const float*>(row)[index];
    if (type == 1) return float(reinterpret_cast<device const half*>(row)[index]);
    if (type == 8) {
        row += (index >> 5) * 34;
        return float(*reinterpret_cast<device const half*>(row)) *
               float(reinterpret_cast<device const char*>(row + 2)[index & 31]);
    }
    if (type == 2) {
        row += (index >> 5) * 18;
        const uint j = index & 31;
        const uint q = (row[2 + (j & 15)] >> ((j >> 4) * 4)) & 15;
        return float(*reinterpret_cast<device const half*>(row)) * float(int(q) - 8);
    }
    if (type == 11) {
        row+=(index>>8)*110;
        const uint j=index&255;
        return q3k_scale(row,j>>4)*float(q3k_code(row,j));
    }
#ifdef MIXED_K
    if (type==14) {
        row+=(index>>8)*210;
        const uint j=index&255, part=(j>>5)&3, lane=j&31;
        const uint lo=(row[(j>>7)*64+(part&1)*32+lane]>>(4*(part>>1)))&15;
        const uint hi=(row[128+(j>>7)*32+lane]>>(2*part))&3;
        const int scale=reinterpret_cast<device const char*>(row+192)[j>>4];
        return float(*reinterpret_cast<device const half*>(row+208))*float(scale)*float(int(lo+16*hi)-32);
    }
    const bool five=type==13;
#else
    constexpr bool five=false;
#endif
    row += (index >> 8) * (five ? 176 : 144);
    const uint j = index & 255, g = j >> 5;
    device const uchar* s = row + 4;
    const uint sc = g < 4 ? s[g] & 63 : (s[g+4] & 15) | ((s[g-4] >> 6) << 4);
    const uint mn = g < 4 ? s[g+4] & 63 : (s[g+4] >> 4) | ((s[g] >> 6) << 4);
    uint q = (row[(five ? 48 : 16) + ((g >> 1) << 5) + (j & 31)] >> ((g & 1) * 4)) & 15;
    if (five) q|=((row[16+(j&31)]>>g)&1)<<4;
    device const half* factors = reinterpret_cast<device const half*>(row);
    return (float(factors[0]) * float(sc)) * float(q) - float(factors[1]) * float(mn);
}
