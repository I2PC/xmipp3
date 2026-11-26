/***************************************************************************
 *
 * Authors:     Federico P. de Isidro-Gomez (federico.pdeisidro@astx.com)
 *
 * Unidad de  Bioinformatica of Centro Nacional de Biotecnologia , CSIC
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
 * 02111-1307  USA
 *
 *  All comments concerning this program package may be sent to the
 *  e-mail address 'xmipp@cnb.csic.es'
 ***************************************************************************/

 #include "astex-faro.h"
 #include "core/metadata_extension.h"
 #include "core/multidim_array.h"
 #include "core/xmipp_fftw.h"
 #include "data/filters.h"
 #include "data/morphology.h"
#include <iostream>
#include <string>
#include <chrono>
#include <cmath>
#include <random>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <algorithm>
#include <limits>




namespace
{
    static std::string trim(const std::string &s)
    {
        const size_t b = s.find_first_not_of(" \t\r\n");
        if (b == std::string::npos) return "";
        const size_t e = s.find_last_not_of(" \t\r\n");
        return s.substr(b, e - b + 1);
    }

    static std::string readAllText(const std::string &fn)
    {
        std::ifstream ifs(fn);
        if (!ifs) REPORT_ERROR(ERR_IO_NOTEXIST, ("Cannot open JSON file: " + fn).c_str());
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return oss.str();
    }

    static std::string jsonRaw(const std::string &j, const std::string &key)
    {
        const std::string k = "\"" + key + "\"";
        size_t p = j.find(k);
        if (p == std::string::npos) REPORT_ERROR(ERR_ARG_INCORRECT, ("Missing key in JSON: " + key).c_str());
        p = j.find(':', p);
        if (p == std::string::npos) REPORT_ERROR(ERR_ARG_INCORRECT, ("Malformed JSON key: " + key).c_str());
        ++p;
        while (p < j.size() && isspace(static_cast<unsigned char>(j[p]))) ++p;
        if (p >= j.size()) REPORT_ERROR(ERR_ARG_INCORRECT, ("Malformed JSON value: " + key).c_str());

        if (j[p] == '"')
        {
            size_t e = j.find('"', p + 1);
            if (e == std::string::npos) REPORT_ERROR(ERR_ARG_INCORRECT, ("Malformed JSON string: " + key).c_str());
            return j.substr(p, e - p + 1);
        }
        if (j[p] == '[')
        {
            int depth = 0;
            size_t e = p;
            for (; e < j.size(); ++e)
            {
                if (j[e] == '[') depth++;
                else if (j[e] == ']')
                {
                    depth--;
                    if (depth == 0) break;
                }
            }
            if (e >= j.size()) REPORT_ERROR(ERR_ARG_INCORRECT, ("Malformed JSON array: " + key).c_str());
            return j.substr(p, e - p + 1);
        }

        size_t e = p;
        while (e < j.size() && j[e] != ',' && j[e] != '}' && j[e] != '\n' && j[e] != '\r') ++e;
        return trim(j.substr(p, e - p));
    }

    static std::string jsonString(const std::string &j, const std::string &key)
    {
        std::string r = jsonRaw(j, key);
        if (r.size() >= 2 && r.front() == '"' && r.back() == '"') return r.substr(1, r.size() - 2);
        REPORT_ERROR(ERR_ARG_INCORRECT, ("JSON key is not string: " + key).c_str());
        return "";
    }

    static double parseSpecialDouble(const std::string &s)
    {
        if (s == "NaN") return std::numeric_limits<double>::quiet_NaN();
        if (s == "Infinity") return std::numeric_limits<double>::infinity();
        if (s == "-Infinity") return -std::numeric_limits<double>::infinity();
        return std::stod(s);
    }

    static double jsonDouble(const std::string &j, const std::string &key)
    {
        return parseSpecialDouble(trim(jsonRaw(j, key)));
    }

    static int jsonInt(const std::string &j, const std::string &key)
    {
        return static_cast<int>(std::llround(jsonDouble(j, key)));
    }

    static std::vector<double> jsonDoubleArray(const std::string &j, const std::string &key)
    {
        const std::string raw = jsonRaw(j, key);
        if (raw.size() < 2 || raw.front() != '[' || raw.back() != ']')
            REPORT_ERROR(ERR_ARG_INCORRECT, ("JSON key is not array: " + key).c_str());

        std::string body = trim(raw.substr(1, raw.size() - 2));
        std::vector<double> out;
        if (body.empty()) return out;

        std::stringstream ss(body);
        std::string tok;
        while (std::getline(ss, tok, ','))
            out.push_back(parseSpecialDouble(trim(tok)));
        return out;
    }

    static bool jsonHasKey(const std::string &j, const std::string &key)
    {
        return j.find("\"" + key + "\"") != std::string::npos;
    }

    static void regenerateFreqMapFromVolume(Image<double> &V, MultidimArray<double> &freqMap)
    {
        FourierTransformer ft;
        MultidimArray<std::complex<double>> V_ft;
        ft.FourierTransform(V(), V_ft, false); // get Fourier grid shape

        freqMap.initZeros(ZSIZE(V_ft), YSIZE(V_ft), XSIZE(V_ft));

        const int nz = static_cast<int>(ZSIZE(V()));
        const int ny = static_cast<int>(YSIZE(V()));

        for (size_t k = 0; k < ZSIZE(V_ft); ++k)
        {
            const int kz = (static_cast<int>(k) <= nz / 2) ? static_cast<int>(k) : static_cast<int>(k) - nz;
            for (size_t i = 0; i < YSIZE(V_ft); ++i)
            {
                const int ky = (static_cast<int>(i) <= ny / 2) ? static_cast<int>(i) : static_cast<int>(i) - ny;
                for (size_t j = 0; j < XSIZE(V_ft); ++j)
                {
                    const int kx = static_cast<int>(j); // half-spectrum axis
                    DIRECT_ZYX_ELEM(freqMap, k, i, j) = std::sqrt(double(kx*kx + ky*ky + kz*kz));
                }
            }
        }
    }
}

// I/O methods ===================================================================
void ProgStatisticalMap::readParams()
{
    exec_mode = checkParam("--mode") ? (std::string)getParam("--mode") : "all";
    if (exec_mode != "characterize" && exec_mode != "analyze" && exec_mode != "all")
        REPORT_ERROR(ERR_ARG_INCORRECT, "--mode must be one of: characterize|analyze|all");

    fn_oroot = getParam("--oroot");
    if (!fn_oroot.empty() && fn_oroot.back() != '/' && fn_oroot.back() != '\\')
        fn_oroot += "/";

    // Defaults for JSON I/O outputs
    fn_output_characterize = fn_oroot + "characterize_output.json";
    fn_output_analyze = fn_oroot + "analyze_output.json";

    if (checkParam("--output_characterize"))
        fn_output_characterize = getParam("--output_characterize");
    if (checkParam("--output_analyze"))
        fn_output_analyze = getParam("--output_analyze");

    sampling_rate = 1.0;
    if (exec_mode == "characterize" || exec_mode == "all")
        sampling_rate = getDoubleParam("--sampling_rate");

    if (exec_mode == "characterize" || exec_mode == "all")
    {
        fn_mapPool_statistical = getParam("--input_reference_pool");
        signal_std_thr = getDoubleParam("--signal_std_thr");

        if (checkParam("--protein_mask") && checkParam("--protein_radius"))
            REPORT_ERROR(ERR_ARG_INCORRECT,"--protein_mask and --protein_radius are Mutually exclusive");
        else if (checkParam("--protein_mask"))
        {
            fn_mask = getParam("--protein_mask");
            proteinMaskProvided = true;
        }
        else
            protein_radius = getDoubleParam("--protein_radius");
    }

    if (exec_mode == "analyze" || exec_mode == "all")
    {
        fn_mapPool = getParam("--input_target_pool");
        significance_thr = getDoubleParam("--significance_thr");

        if (checkParam("--remove_dust_size"))
        {
            remove_small_components = true;
            remove_small_components_size = getIntParam("--remove_dust_size");
        }
        else
        {
            remove_small_components = false;
        }
    }

    if (exec_mode == "analyze")
    {
        if (!checkParam("--input_characterize"))
            REPORT_ERROR(ERR_ARG_MISSING, "--input_characterize is required in --mode analyze");
        fn_input_characterize = getParam("--input_characterize");
    }
}

void ProgStatisticalMap::defineParams()
{
    // Usage
    addUsageLine("Statistical Maps characterizes the expected state of a specimen from a reference ensemble of cryo-EM reconstructions. A target map is then compared against this ");
    addUsageLine("statistical model to identify significant density deviations and unexpected structural features. Optionally, statistically significant regions can be enhanced ");
    addUsageLine("through map weighting to improve the visualization of weak signals.\n");
    
    addUsageLine("Statistical map pipeline owns three execution modes: characterize | analyze | all.");
    addUsageLine("Mode characterize: analises a reference map pool and producia statistical characterization fo the enample to posteriorly characterize any target map against it.");
    addUsageLine("Mode analyze: given a characterized reference pool (characterize mode output) it analyses a set of target maps to detect statiscally signifinicant regions. .");
    addUsageLine("Mode all: runs characterize then analyze in one pass.\n");

    // General parameters
    addParamsLine("[--mode <mode=all>]                        : (general) Execution mode: characterize | analyze | all.");
    addParamsLine("--oroot <oroot=\"\">                       : (general) Output root folder.");
    addParamsLine("[--sampling_rate <sampling_rate=1.0>]      : (characterize/all) Sampling rate (A/px).");

    // Characterize parameters
    addParamsLine("[--input_reference_pool <md=\"\">]         : (characterize/all) Metadata map-pool for characterization. This collection of maps defines the reference ensemble for statistical analysis.");
    addParamsLine("[--output_characterize <fn=\"\">]          : (characterize) Output characterize JSON (default: <oroot>/characterize_output.json). Output metadata containing characterization results for the reference ensemble.");
    addParamsLine("[--protein_radius <protein_radius=-1>]     : (characterize/all) ROI radius (A). Mutually exclusive with --protein_mask. Delimits the region of interest for statistical analysis.");
    addParamsLine("[--protein_mask <protein_mask=\"\">]       : (characterize/all) ROI mask. Mutually exclusive with --protein_radius. Delimits the region of interest for statistical analysis.");
    addParamsLine("[--signal_std_thr <signal_std_thr=1.6>]    : (characterize/all) Number of standard deviations threshold for signal consideration. Defines the threshold for considering a voxel as signal within the ROI. Voxels with values above this threshold are considered for statistical analysis.");

    // Analyze parameters
    addParamsLine("[--input_target_pool <md=\"\">]             : (analyze/all) Metadata map-pool to analyze (or single map as path). This collection of maps will be compared against the characterized reference ensemble to identify statistically significant deviations.");
    // processDefaultComment("-i","-i <input_file>");
    // addParamsLine("alias --input_target_pool;");
    addParamsLine("[--input_characterize <fn=\"\">]           : (analyze) Input characterize JSON. Metadata containing characterization results for the reference ensemble. Required in analyze mode.");
    addParamsLine("[--output_analyze <fn=\"\">]               : (analyze/all) Output analyze JSON (default: <oroot>/analyze_output.json). Output metadata containing analysis results for the target maps.");
    addParamsLine("[--significance_thr <significance_thr=3>]  : (analyze/all) Z-score threshold. Defines the threshold for considering a voxel as statistically significant in the analysis of target maps.");
    addParamsLine("[--remove_dust_size <remove_dust_size=5>]  : (analyze/all) Remove small components in different mask. If specified, small densities (dust) detected as significant deviations with size below this threshold will be removed. If not specified, no removal of small components will be performed.");
}

void ProgStatisticalMap::show() const
{
    if (!verbose) return;
    std::cout << "\nExecution mode:\t" << exec_mode << std::endl;

    std::string maskMessage;
    if (proteinMaskProvided) 
    {
        maskMessage = "Input mask for ROI definition:\t" + fn_mask;
    } 
    else 
    {
        maskMessage = "Protein radius for ROI definition:\t" + std::to_string(protein_radius);
    }

	std::cout
    << std::endl
	<< "Input metadata with map pool for analysis:\t" << fn_mapPool << std::endl
	<< "Input metadata with map pool for statistical map calculation:\t" << fn_mapPool_statistical << std::endl
	<< "Output location for statistical volumes:\t" << fn_oroot << std::endl
    << maskMessage << std::endl
	<< "Sampling rate:\t" << sampling_rate << std::endl
	<< "Significance Z-score threshold:\t" << significance_thr << std::endl;

    if (remove_small_components)
    {
        std::cout << "Remove small components in different mask: Yes (size: " << remove_small_components_size << " voxels)" << std::endl;
    }
    else
    {
        std::cout << "Remove small components in different mask: No" << std::endl;
    }
}

void ProgStatisticalMap::writeCharacterizeOutputJson()
{
    const bool hasSep = (!fn_oroot.empty() && (fn_oroot.back() == '/' || fn_oroot.back() == '\\'));
    const FileName sep = hasSep ? "" : "/";
    const FileName root = fn_oroot + sep;

    const FileName fn_roi  = root + "statsMap_ROI_mask.mrc";
    const FileName fn_freq = root + "statsMap_freqMap.mrc";

    {
        Image<int> saveMask;
        saveMask() = ROI_mask;
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
        saveMask.write(fn_roi);

        Image<double> saveFreq;
        saveFreq() = fscoh.freqMap;
        saveFreq.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
        saveFreq.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
        saveFreq.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
        saveFreq.write(fn_freq);
    }

    const FileName outfn = fn_output_characterize;
    std::ofstream ofs(outfn);
    if (!ofs) REPORT_ERROR(ERR_IO_NOWRITE, ("Cannot write: " + outfn).c_str());

    ofs << std::setprecision(17);
    ofs << "{\n";
    ofs << "  \"sampling_rate\": " << sampling_rate << ",\n";
    ofs << "  \"Ndim\": " << Ndim << ",\n";
    ofs << "  \"signal_std_thr\": " << signal_std_thr << ",\n";
    ofs << "  \"proteinMaskProvided\": " << (proteinMaskProvided ? 1 : 0) << ",\n";
    if (proteinMaskProvided)
        ofs << "  \"fn_mask\": \"" << fn_mask << "\",\n";
    else
        ofs << "  \"protein_radius\": " << protein_radius << ",\n";

    // restore paths needed by analyze mode
    ofs << "  \"fn_out_avg_map\": \"" << fn_out_avg_map << "\",\n";
    ofs << "  \"fn_out_std_map\": \"" << fn_out_std_map << "\",\n";
    ofs << "  \"fn_out_median_map\": \"" << fn_out_median_map << "\",\n";
    ofs << "  \"fn_out_mad_map\": \"" << fn_out_mad_map << "\",\n";
    ofs << "  \"fn_roi_mask\": \"" << fn_roi << "\",\n";
    ofs << "  \"fn_freq_map\": \"" << fn_freq << "\",\n";

    ofs << "  \"FSCoh_thr\": " << fscoh.FSCoh_thr << ",\n";
    ofs << "  \"FSCoh_resolution\": " << fscoh.FSCoh_res << ",\n";
    ofs << "  \"indexThr\": " << fscoh.indexThr << ",\n";

    ofs << "  \"FSCoh_values\": [";
    bool first = true;
    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(fscoh.FSCoh)
    {
        if (!first) ofs << ", ";
        ofs << DIRECT_MULTIDIM_ELEM(fscoh.FSCoh, n);
        first = false;
    }
    ofs << "],\n";

    ofs << "  \"FSCoh_freq_physical\": [";
    first = true;
    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(fscoh.FSCoh_freq_physical)
    {
        if (!first) ofs << ", ";
        const double v = DIRECT_MULTIDIM_ELEM(fscoh.FSCoh_freq_physical, n);
        if (std::isnan(v)) ofs << "NaN";
        else if (std::isinf(v)) ofs << (v > 0 ? "Infinity" : "-Infinity");
        else ofs << v;
        first = false;
    }
    ofs << "]\n"; // removed freqMap_values (3D)

    ofs << "}\n";
}

void ProgStatisticalMap::loadCharacterizeInputJson()
{
    const std::string j = readAllText((std::string)fn_input_characterize);

    sampling_rate = jsonDouble(j, "sampling_rate");
    Ndim = (size_t)jsonInt(j, "Ndim");
    signal_std_thr = jsonDouble(j, "signal_std_thr");
    proteinMaskProvided = (jsonInt(j, "proteinMaskProvided") != 0);

    if (proteinMaskProvided)
    {
        fn_mask = jsonHasKey(j, "fn_mask") ? jsonString(j, "fn_mask") : "";
        protein_radius = -1.0;
    }
    else
    {
        protein_radius = jsonHasKey(j, "protein_radius") ? jsonDouble(j, "protein_radius") : -1.0;
        fn_mask = "";
    }

    // restore reading of stored paths
    fn_out_avg_map = jsonString(j, "fn_out_avg_map");
    fn_out_std_map = jsonString(j, "fn_out_std_map");
    fn_out_median_map = jsonString(j, "fn_out_median_map");
    fn_out_mad_map = jsonString(j, "fn_out_mad_map");
    const FileName fn_roi = jsonString(j, "fn_roi_mask");

    avgVolume.read(fn_out_avg_map);
    stdVolume.read(fn_out_std_map);
    medianMap.read(fn_out_median_map);
    MADMap.read(fn_out_mad_map);

    {
        Image<int> roiImg; roiImg.read(fn_roi); ROI_mask = roiImg();
    }

    if (jsonHasKey(j, "fn_freq_map"))
    {
        const FileName fn_freq = jsonString(j, "fn_freq_map");
        Image<double> freqImg;
        freqImg.read(fn_freq);
        fscoh.freqMap = freqImg();
    }

    // RESTORED: needed so analyze does not run with indexThr=0
    fscoh.FSCoh_thr = jsonDouble(j, "FSCoh_thr");
    fscoh.FSCoh_res = jsonDouble(j, "FSCoh_resolution");
    fscoh.indexThr  = jsonDouble(j, "indexThr");

    {
        auto v = jsonDoubleArray(j, "FSCoh_values");
        fscoh.FSCoh.initZeros(v.size());
        size_t i = 0;
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(fscoh.FSCoh)
            DIRECT_MULTIDIM_ELEM(fscoh.FSCoh, n) = v[i++];
    }
    {
        auto v = jsonDoubleArray(j, "FSCoh_freq_physical");
        fscoh.FSCoh_freq_physical.initZeros(v.size());
        size_t i = 0;
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(fscoh.FSCoh_freq_physical)
            DIRECT_MULTIDIM_ELEM(fscoh.FSCoh_freq_physical, n) = v[i++];
    }

    Xdim = XSIZE(avgVolume());
    Ydim = YSIZE(avgVolume());
    Zdim = ZSIZE(avgVolume());
    dimInitialized = true;

    // Keep legacy behavior consistent with mode=all:
    // recompute positiveMask per target map in preprocessMap().
    useStoredCharacterizationMasks = false;
}

void ProgStatisticalMap::writeCalculatedParamsJson()
{
    const std::string outfn = (std::string)fn_output_analyze;
    std::ofstream ofs(outfn);
    if (ofs.is_open()) {
        ofs << std::setprecision(17);
        ofs << "{\n";

        // Write FSCoh threshold and values
        ofs << "  \"FSCoh_thr\": " << fscoh.FSCoh_thr << ",\n";
        ofs << "  \"FSCoh_resolution\": " << fscoh.FSCoh_res << ",\n";
        ofs << "  \"indexThr\": " << fscoh.indexThr << ",\n";

        ofs << "  \"FSCoh_values\": [";
        bool first = true;
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(fscoh.FSCoh)
        {
            if (!first) ofs << ", ";
            ofs << DIRECT_MULTIDIM_ELEM(fscoh.FSCoh, n);
            first = false;
        }
        ofs << "],\n";

        ofs << "  \"FSCoh_freq_physical\": [";
        first = true;
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(fscoh.FSCoh_freq_physical)
        {
            if (!first)
                ofs << ", ";
        
            double v = DIRECT_MULTIDIM_ELEM(fscoh.FSCoh_freq_physical, n);
        
            if (std::isnan(v))
                ofs << "NaN";
            else if (std::isinf(v))
                ofs << (v > 0 ? "Infinity" : "-Infinity");
            else
                ofs << v;
        
            first = false;
        }
        ofs << "],\n";

        // Write frequency vector units
        ofs << "  \"freq_physical_unit\": \"1/A\",\n";

        // Write per-map POFs. Note: calculatedPOFs is accumulated at each weightMap call
        ofs << "  \"mapPOFs\": {\n";
        for (size_t i = 0; i < calculatedPOFs.size(); ++i) {
            std::ostringstream name;
            name << calculatedPOFs[i].first;
            ofs << "    \"" << name.str() << "\": " << calculatedPOFs[i].second;
            if (i + 1 < calculatedPOFs.size()) ofs << ",\n";
            else ofs << "\n";
        }
        ofs << "  }\n";

        ofs << "}\n";
        ofs.close();
        #ifdef VERBOSE_OUTPUT
        std::cout << "Wrote calculated parameters to: " << outfn << std::endl;
        #endif
    }
    else
    {
        std::cerr << "[WARN] Could not open JSON output file: " << outfn << std::endl;
    }
    // JSON writer finished
}


// Main method ===================================================================
void ProgStatisticalMap::runCharacterizePhase()
{
    calculateFSCoh();

    mapPoolMD.read(fn_mapPool_statistical);
    Ndim = mapPoolMD.size();
    size_t volCounter = 0;

    for (const auto& row : mapPoolMD)
	{
        row.getValue(MDL_IMAGE, fn_V);

        #ifdef VERBOSE_OUTPUT
        std::cout << "    Processing volume " << fn_V << " for statistical pool characterization" << std::endl;
        #endif

        V.clear();
        V.read(fn_V); 

        if (!dimInitialized)
        {
            // Generate side info
            generateSideInfo();

            #ifdef DEBUG
            std::cout 
            << "Xdim: " << Xdim << std::endl
            << "Ydim: " << Ydim << std::endl
            << "Zdim: " << Zdim << std::endl
            << "Ndim: " << Ndim << std::endl;
            #endif

            referenceMapPool().initZeros(Ndim, Zdim, Ydim, Xdim);
            avgVolume().initZeros(Zdim, Ydim, Xdim);
            stdVolume().initZeros(Zdim, Ydim, Xdim);
            medianMap().initZeros(Zdim, Ydim, Xdim);
            MADMap().initZeros(Zdim, Ydim, Xdim);

            dimInitialized = true;
        }

        preprocessMap(fn_V);
        processStaticalMap();

        // Load preprocess map in reference map pool
        for(size_t k = 0; k < Zdim; k++)
	    {
            for(size_t j = 0; j <Xdim; j++)
            {
                for(size_t i = 0; i < Ydim; i++)
                {
                    DIRECT_NZYX_ELEM(referenceMapPool(), volCounter, k, i, j) = DIRECT_ZYX_ELEM(V(), k, i, j);
                }
            }
        }

        volCounter++;
    }

    #ifdef VERBOSE_OUTPUT
    std::cout << std::endl;
    #endif

    // Calculate median map
    computeMedianMap();
    writeMedianMap();

    computemMADMap();
    writeMadMap();

    computeStatisticalMaps();
    writeStatisticalMap();

    #ifdef VERBOSE_OUTPUT
    std::cout << "\nInput map pool statistically characterized succesfully!!" << std::endl;
    #endif
}

void ProgStatisticalMap::runAnalyzePhase()
{
    calculatedPOFs.clear();

    const bool analyzeOnly = (exec_mode == "analyze");
    bool freqMapReady = (XSIZE(fscoh.freqMap) > 0 && YSIZE(fscoh.freqMap) > 0 && ZSIZE(fscoh.freqMap) > 0);

    mapPoolMD.read(fn_mapPool);
    for (const auto& row : mapPoolMD)
	{
        row.getValue(MDL_IMAGE, fn_V);
        V.clear(); 
        V.read(fn_V);

        // Validate target map dimensions against characterize dimensions
        if (XSIZE(V()) != Xdim || YSIZE(V()) != Ydim || ZSIZE(V()) != Zdim)
        {
            REPORT_ERROR(ERR_ARG_INCORRECT,
                         formatString("Target map '%s' dimensions (%zu,%zu,%zu) do not match characterize dimensions (%zu,%zu,%zu).",
                                      fn_V.c_str(),
                                      XSIZE(V()), YSIZE(V()), ZSIZE(V()),
                                      Xdim, Ydim, Zdim));
        }

        // Only for analyze-only mode
        if (!freqMapReady)
        {
            regenerateFreqMapFromVolume(V, fscoh.freqMap);
            freqMapReady = true;
        }

        preprocessMap(fn_V);

        V_Zscores().initZeros(Zdim, Ydim, Xdim);
        coincidentMask.initZeros(Zdim, Ydim, Xdim);
        differentMask.initZeros(Zdim, Ydim, Xdim);

        calculateZscoresMap();
        writeZscoresMap(fn_V);

        weightMap();
        calculatedPOFs.emplace_back(fn_V, partialOccupancyFactor);
        writeWeightedMap(fn_V);
        writeMask(fn_V);
    }
}

void ProgStatisticalMap::run()
{
    auto t1 = std::chrono::high_resolution_clock::now();

    if (exec_mode == "analyze")
        loadCharacterizeInputJson();

    show();

    if (exec_mode == "characterize")
    {
        runCharacterizePhase();
        writeCharacterizeOutputJson();
    }
    else if (exec_mode == "analyze")
    {
        runAnalyzePhase();
        writeCalculatedParamsJson();
    }
    else // all
    {
        runCharacterizePhase();
        writeCharacterizeOutputJson();
        runAnalyzePhase();
        writeCalculatedParamsJson();
    }

    auto t2 = std::chrono::high_resolution_clock::now();
    std::cout << "Execution time: "
              << std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count()
              << " ms" << std::endl;
}

void ProgStatisticalMap::preprocessMap(FileName fnIn)
{
    #ifdef VERBOSE_OUTPUT
    std::cout << "    Preprocessing input map..." << std::endl;
    #endif

    // LPF map up to coherent resolution threshold (remove uncoherent frequencies)
    FourierTransformer ft;
    MultidimArray<std::complex<double>> V_ft;
	ft.FourierTransform(V(), V_ft, false);

    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(V_ft)
    {
        if (DIRECT_MULTIDIM_ELEM(fscoh.freqMap, n) > fscoh.indexThr)
        {
            DIRECT_MULTIDIM_ELEM(V_ft,  n) = 0;
        }
    }

    ft.inverseFourierTransform();

    #ifdef VERBOSE_OUTPUT
    std::cout << "    Low-pass filtering applied up to frequency index: " << fscoh.indexThr << std::endl;
    #endif

    // Create mask with only positive values
    double avg;
    double std;
    V().computeAvgStdev_within_binary_mask(ROI_mask, avg, std);

    if (!useStoredCharacterizationMasks)
    {
        if (proteinMaskProvided)
        {
            positiveMask = ROI_mask;
        }
        else
        {
            positiveMask.initZeros(Zdim, Ydim, Xdim);
            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(V())
                if (DIRECT_MULTIDIM_ELEM(V(), n) > 1 * std && DIRECT_MULTIDIM_ELEM(ROI_mask, n) > 0)
                    DIRECT_MULTIDIM_ELEM(positiveMask, n) = 1;
        }
    }

    // Normalize map on positive densities dividing by std
    V().computeAvgStdev_within_binary_mask(positiveMask, avg, std);

    #ifdef VERBOSE_OUTPUT  
    std::cout << "    Normalizing map by stdev value of positive densities: " << std << std::endl;
    #endif

    // Safety check of empty map
    if (avg == 0)
    {
        std::cerr << "  [ERR] Map average null!" << std::endl;
    }
    if (std == 0)
    {
        std::cerr << "  [ERR] Map std null!" << std::endl;
    }


    // Normalize map
    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(V())
    {
        DIRECT_MULTIDIM_ELEM(V(), n) = DIRECT_MULTIDIM_ELEM(V(), n) / std;
    }

    #ifdef DEBUG_OUTPUT_FILES
    // Build base name
    const size_t s = fnIn.find_last_of("/\\");
    const size_t d = fnIn.find_last_of('.');
    const size_t start = (s == FileName::npos ? 0 : s + 1);
    const size_t end = (d == FileName::npos || d <= s ? fnIn.size() : d);
    const FileName base = fnIn.substr(start, end - start);

    // Build output with unique suffix
    const bool hasSep = (!fn_oroot.empty() && (fn_oroot.back() == '/' || fn_oroot.back() == '\\'));
    const FileName sep = hasSep ? "" : "/";
    FileName fnOut;
    for (int i = 0;; ++i) {
        fnOut = fn_oroot + sep + base + "_preprocess" + (i ? "_" + std
            ::to_string(i) : "") + ".mrc";
        std::ifstream f(fnOut);
        if (!f.good()) break;
    }

    V.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
    V.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
    V.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
    V.write(fnOut);

    std::cout << "    Preprocessed map saved at: " << fnOut << std::endl;
    #endif
}

void ProgStatisticalMap::processStaticalMap()
{ 
    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(V())
    {
        // Reuse avg and std maps for sum and sum^2 (memory efficient)
        double value = DIRECT_MULTIDIM_ELEM(V(),n);
        DIRECT_MULTIDIM_ELEM(avgVolume(),n) += value;   // sum
        DIRECT_MULTIDIM_ELEM(stdVolume(),n) += value * value;   // sum squared
    }
}

void ProgStatisticalMap::computeMedianMap()
{ 
    #ifdef VERBOSE_OUTPUT
    std::cout << "    Calculating median map..." << std::endl;
    #endif

    std::vector<double> voxelValues;
    voxelValues.reserve(Ndim);

    // Iterate for every voxel in the volume's shape
    for(size_t k = 0; k < Zdim; k++)
	{
        for(size_t j = 0; j <Xdim; j++)
		{
			for(size_t i = 0; i < Ydim; i++)
            {
                if (DIRECT_ZYX_ELEM(ROI_mask, k, i, j) > 0)
                {
                    for (size_t n = 0; n < Ndim; n++)
                    {
                        voxelValues.push_back(DIRECT_NZYX_ELEM(referenceMapPool(), n, k, i, j));
                    }

                    DIRECT_ZYX_ELEM(medianMap(), k, i, j) = median(voxelValues);
                    voxelValues.clear();
                }
            }
        }
    }
}

void ProgStatisticalMap::computemMADMap()
{ 
    #ifdef VERBOSE_OUTPUT
    std::cout << "    Calculating MAD map..." << std::endl;
    #endif

    std::vector<double> voxelValues;
    voxelValues.reserve(Ndim);

    // Iterate for every voxel in the volume's shape
    for(size_t k = 0; k < Zdim; k++)
	{
        for(size_t j = 0; j <Xdim; j++)
		{
			for(size_t i = 0; i < Ydim; i++)
            {
                if (DIRECT_ZYX_ELEM(ROI_mask, k, i, j) > 0)
                {
                    for (size_t n = 0; n < Ndim; n++)
                    {
                        voxelValues.push_back(abs(DIRECT_NZYX_ELEM(referenceMapPool(), n, k, i, j) - DIRECT_ZYX_ELEM(medianMap(), k, i, j)));
                    }

                    DIRECT_ZYX_ELEM(MADMap(), k, i, j) = median(voxelValues);
                    voxelValues.clear();
                }                
            }
        }
    }
}


void ProgStatisticalMap::computeStatisticalMaps()
{
    #ifdef VERBOSE_OUTPUT
    std::cout << "    Computing statisical map..." << std::endl;
    #endif

    // Compute mean and standard deviation maps
    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(avgVolume())
    {
        double sum  = DIRECT_MULTIDIM_ELEM(avgVolume(),n);
        double sum2 = DIRECT_MULTIDIM_ELEM(stdVolume(),n);
        double mean = sum/Ndim;

        DIRECT_MULTIDIM_ELEM(avgVolume(),n) = mean;
        DIRECT_MULTIDIM_ELEM(stdVolume(),n) = sqrt(sum2/Ndim - mean*mean);
    }

    // Update positive mask from average map for posterior analysis (std>1 in protein radius)
    if (proteinMaskProvided) 
    {
        positiveMask = ROI_mask;
    } 
    else 
    {
        
        double avg_av, std_av;
        avgVolume().computeAvgStdev_within_binary_mask(ROI_mask, avg_av, std_av);
        (void)avg_av; // intentionally unused; only std_av is needed
        std::cout << "    STD of avgVolume() in ROI_mask mask: " << std_av << std::endl;

        positiveMask.initZeros(Zdim, Ydim, Xdim);

        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(avgVolume())
        {
            // Here we update positive mask on the average map so region definition is more robust
            if (DIRECT_MULTIDIM_ELEM(avgVolume(), n) > signal_std_thr*std_av && DIRECT_MULTIDIM_ELEM(ROI_mask, n) > 0)
            {
                DIRECT_MULTIDIM_ELEM(positiveMask, n) = 1;
            }
        }
    }

    #ifdef DEBUG_OUTPUT_FILES
    Image<int> saveImage;
    std::string debugFileFn = fn_oroot + "positive_mask.mrc";

    saveImage() = positiveMask;
    saveImage.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
    saveImage.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
    saveImage.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
    saveImage.write(debugFileFn);

    std::cout << "    Positive mask saved at: " << debugFileFn << std::endl;
    #endif   
}

void ProgStatisticalMap::calculateZscoresMap()
{
    #ifdef VERBOSE_OUTPUT
    std::cout << "    Calculating Zscore MAD map..." << std::endl;
    #endif

    double mapMAD;
    double foo;
    MADMap().computeAvgStdev_within_binary_mask(positiveMask, mapMAD, foo);
    (void)foo; // intentionally unused; only average(MAD) is used
    mapMAD = mapMAD * 1.4826; // Scale MAD to estimate sigma under normality

    #ifdef VERBOSE_OUTPUT
    std::cout << "    Global MAD value: " << mapMAD << std::endl;
    #endif

    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(V())
    {
        if (DIRECT_MULTIDIM_ELEM(ROI_mask,n) > 0)
        {
            const double zscore =
                (DIRECT_MULTIDIM_ELEM(V(),n) - DIRECT_MULTIDIM_ELEM(avgVolume(),n)) /
                sqrt(mapMAD*mapMAD +
                     DIRECT_MULTIDIM_ELEM(stdVolume(),n)*DIRECT_MULTIDIM_ELEM(stdVolume(),n));

            DIRECT_MULTIDIM_ELEM(V_Zscores(), n) = zscore;
        }
    }

    // Calculate different mask
    #ifdef VERBOSE_OUTPUT
    std::cout << "    Calculating different mask..." << std::endl;
    #endif

    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(V_Zscores())
    {
        if (DIRECT_MULTIDIM_ELEM(ROI_mask,n) > 0)
        {
            if (DIRECT_MULTIDIM_ELEM(V_Zscores(), n) > significance_thr)
            {
                DIRECT_MULTIDIM_ELEM(differentMask,n) = 1;
            }
        }
    }

    // Apply morphological operations to clean different mask
    // double epsilon = 1e-5;
    // MultidimArray<double> differentMask_double;
    // differentMask_double.initZeros(Zdim, Ydim, Xdim);

    // FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(differentMask)
    // {
    //     DIRECT_MULTIDIM_ELEM(differentMask_double, n) = 1.0 * DIRECT_MULTIDIM_ELEM(differentMask, n);
    // }

    // removeSmallComponents(differentMask_double, 5);

    // MultidimArray<double> differentMask_double_tmp = differentMask_double;
    // int neig = 18;   // Neighbourhood
    // int count = 0;  // Min number of empty elements in neighbourhood
    // int size = 5;   // Number of iterations or erosion 
    //  closing3D(differentMask_double_tmp, differentMask_double, neig, count, size);

    // FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(differentMask_double)
    // {
    //     if (DIRECT_MULTIDIM_ELEM(differentMask_double, n) > epsilon)
    //     {
    //         DIRECT_MULTIDIM_ELEM(differentMask, n) = 1;
    //     }
    //     else
    //     {
    //         DIRECT_MULTIDIM_ELEM(differentMask, n) = 0;
    //     }
    // }

    // Calculate coincident mask
    #ifdef VERBOSE_OUTPUT
    std::cout << "    Calculating coincident mask..." << std::endl;
    #endif

    // Normalize map on positive densities dividing by std
    double avg_v, std_v;
    V().computeAvgStdev_within_binary_mask(positiveMask, avg_v, std_v);
    (void)avg_v; // keep call/signature, silence unused local
    std::cout << "    std of V() in postive mask: " << std_v << std::endl;

    double avg_av, std_av;
    avgVolume().computeAvgStdev_within_binary_mask(positiveMask, avg_av, std_av);
    (void)avg_av; // keep call/signature, silence unused local
    std::cout << "    std of avgVolume() in postive mask: " << std_av << std::endl;

    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(V())
    {
        if (DIRECT_MULTIDIM_ELEM(positiveMask,n) > 0)
        {
            // Reward signal consistency (over the noise)
            bool consistency = abs(DIRECT_MULTIDIM_ELEM(V_Zscores(), n)) < 1;
            
            // Reward signal intensity
            bool intesity = DIRECT_MULTIDIM_ELEM(V(),n) > signal_std_thr * std_v && DIRECT_MULTIDIM_ELEM(avgVolume(),n) > signal_std_thr * std_av;

            if (intesity && consistency)
                DIRECT_MULTIDIM_ELEM(coincidentMask,n) = 1;
        }
    }

    #ifdef VERBOSE_OUTPUT
    std::cout << "    Zscore MAD map calculated successfully!" << std::endl;
    #endif
}


void ProgStatisticalMap::weightMap()
{
    #ifdef VERBOSE_OUTPUT
    std::cout << "    Calculating POF (comparing P95 in each region)..." << std::endl;
    #endif

    // ---------------------------
    // Parámetros fijos y estables
    // ---------------------------
    const double Q = 0.95;
    const size_t BOOTSTRAP_ITERS = 1000;
    const size_t N_BOOT_DEFAULT = 2000; 
    const double CI_ALPHA       = 0.05;

    // ------------------------------------------------------------------------------------------------------
    // FOR TESTING) Cargar máscara diferente
    // Image<int> readMask;
    
    // Tripamal
    // readMask.read("/home/fpdeisidro/testBench/publication_FSCoh+StatMaps/Tripamal_PO/fullOccDifferentMask.mrc");
    // readMask.read("/home/fpdeisidro/testBench/publication_FSCoh+StatMaps/Tripamal_PO/StatisticalMaps_TM_localAlignment_BestResultsSoFar/100_postprocess_rescaled_differentMask.mrc");
    // readMask.read("/home/fpdeisidro/testBench/publication_FSCoh+StatMaps/Tripamal_PO_DB/StatisticalMaps_paper/P0_100_differentMask.mrc");
    
    // Betagal
    // readMask.read("/home/fpdeisidro/testBench/publication_FSCoh+StatMaps/Betagal_PO/StatisticalMaps_paper/00100_postprocess_rescaled_ali_differentMask.mrc");

    // differentMask = readMask();
    // ------------------------------------------------------------------------------------------------------

    // 1) Definir región de fondo (como la región dilatada de la máscara diferente)
    double epsilon = 1e-6;
    MultidimArray<double> differentMask_double;
    differentMask_double.initZeros(Zdim, Ydim, Xdim);

    MultidimArray<double> differentMask_dilated_double;
    differentMask_dilated.initZeros(Zdim, Ydim, Xdim);
    differentMask_dilated_double.initZeros(Zdim, Ydim, Xdim);

    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(positiveMask)
    {
        DIRECT_MULTIDIM_ELEM(differentMask_double, n) = 1.0 * DIRECT_MULTIDIM_ELEM(differentMask, n);
    }

    int neig = 18;  // Neighbourhood
    int count = 1;  // Min number of empty elements in neighbourhood
    int size = 1;   // Number of iterations

    // Remove small components to avoid dilating noise
    if (remove_small_components)
    {
        removeSmallComponents(differentMask_double, remove_small_components_size);
    }

    dilate3D(differentMask_double, differentMask_dilated_double, neig, count, size);

    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(differentMask_dilated)
    {
        // Update different mask (after remove small components)
        if (DIRECT_MULTIDIM_ELEM(differentMask_double, n) > epsilon)
        {
            DIRECT_MULTIDIM_ELEM(differentMask, n) = 1;
        }
        else
        {
            DIRECT_MULTIDIM_ELEM(differentMask, n) = 0;
        }

        // Create dilated mask 
        if (DIRECT_MULTIDIM_ELEM(differentMask_dilated_double, n) > epsilon)
        {
            DIRECT_MULTIDIM_ELEM(differentMask_dilated, n) = 1;
        }
    }
    
    // 2) Extraer valores de mapa en cada ROI (igual que antes)
    std::vector<double> valsCoincident, valsDifferent, valsBackground;
    valsCoincident.reserve(4096);
    valsDifferent.reserve(4096);
    valsBackground.reserve(4096);

    // Capture values from coincident, different and background ROIs
    // double epsilon = 1e-5;

    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(V())
    {
        if (DIRECT_MULTIDIM_ELEM(coincidentMask, n) > 0)
            valsCoincident.push_back(DIRECT_MULTIDIM_ELEM(V(), n));
        
        if (DIRECT_MULTIDIM_ELEM(differentMask, n) > 0)
            valsDifferent.push_back(DIRECT_MULTIDIM_ELEM(V(), n));
        
        if ((DIRECT_MULTIDIM_ELEM(differentMask_dilated, n) > epsilon) && !(DIRECT_MULTIDIM_ELEM(differentMask, n) > epsilon) && !(DIRECT_MULTIDIM_ELEM(coincidentMask, n) > epsilon))
            valsBackground.push_back(DIRECT_MULTIDIM_ELEM(V(), n));
    }

    const size_t nC = valsCoincident.size();
    const size_t nD = valsDifferent.size();
    const size_t nB = valsBackground.size();
    
    #ifdef VERBOSE_OUTPUT
    std::cout << "        ROI sizes: coincident=" << nC << ", different=" << nD << ", background=" << nB << std::endl;
    #endif

    if (nC == 0 || nD == 0 || nB == 0) {
        std::cerr << "  [WARN] Empty ROI; skipping correction." << std::endl;
        return;
    }

    // 3) Percentil helper (linear interpolation)
    auto percentile_of = [](const std::vector<double>& v, double q) -> double {
        if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
        std::vector<double> tmp = v;
        std::sort(tmp.begin(), tmp.end());
        const double pos = q * (tmp.size() - 1);
        const size_t idx = static_cast<size_t>(pos);
        const double frac = pos - idx;
        if (idx + 1 < tmp.size())
            return tmp[idx] * (1.0 - frac) + tmp[idx + 1] * frac;
        return tmp[idx];
    };

    // 4) rawPOF (no bootstrap) for reference
    const double S_coinc = percentile_of(valsCoincident, Q);
    const double S_diff  = percentile_of(valsDifferent, Q);
    const double S_background  = percentile_of(valsBackground, Q);
    if (S_coinc <= 0.0) {
        std::cerr << "  [WARN] Reference percentile <= 0; skipping correction." << std::endl;
        return;
    }
    const double rawPOF = (S_diff-S_background) / (S_coinc-S_background);

    #ifdef VERBOSE_OUTPUT
    std::cout << "        p" << int(Q*100) << " coincident --------------------> " << S_coinc << std::endl;
    std::cout << "        p" << int(Q*100) << " different  --------------------> " << S_diff  << std::endl;
    std::cout << "        p" << int(Q*100) << " background --------------------> " << S_background  << std::endl;
    std::cout << "        raw POF (fixed-percentile) --------------> " << rawPOF << std::endl;
    #endif

    // 5) Bootstrap
    const size_t N_BOOT = std::min({N_BOOT_DEFAULT, nC, nD, nB});

    #ifdef VERBOSE_OUTPUT
    std::cout << "        Bootstrap: N=" << N_BOOT << " iters=" << BOOTSTRAP_ITERS << std::endl;
    #endif

    std::mt19937 rng(12345);
    std::uniform_int_distribution<size_t> uniC(0, nC - 1);
    std::uniform_int_distribution<size_t> uniD(0, nD - 1);
    std::uniform_int_distribution<size_t> uniB(0, nB - 1);

    std::vector<double> pofSamples;
    pofSamples.reserve(BOOTSTRAP_ITERS);

    std::vector<double> sampleC; sampleC.reserve(N_BOOT);
    std::vector<double> sampleD; sampleD.reserve(N_BOOT);
    std::vector<double> sampleB; sampleB.reserve(N_BOOT);

    for (size_t k = 0; k < BOOTSTRAP_ITERS; ++k)
    {
        sampleC.clear();
        sampleD.clear();
        sampleB.clear();
        for (size_t i = 0; i < N_BOOT; ++i) {
            sampleC.push_back(valsCoincident[uniC(rng)]);
            sampleD.push_back(valsDifferent[uniD(rng)]);
            sampleB.push_back(valsBackground[uniB(rng)]);
        }
        const double S_coinc_bs      = percentile_of(sampleC, Q);
        const double S_diff_bs       = percentile_of(sampleD, Q);
        const double S_background_bs = percentile_of(sampleB, Q);
        
        if (S_background_bs > S_coinc_bs || S_background > S_diff_bs)
        {
            pofSamples.push_back(S_diff_bs / S_coinc_bs);
        }
        else
        {
            pofSamples.push_back((S_diff_bs - S_background_bs) / (S_coinc_bs - S_background_bs));
        }
    }

    if (pofSamples.empty()) {
        std::cerr << "    [WARN] Bootstrap failed; skipping correction." << std::endl;
        return;
    }

    std::sort(pofSamples.begin(), pofSamples.end());
    auto p_boot = [&](double q)->double {
        const double pos = q * (pofSamples.size() - 1);
        const size_t idx = static_cast<size_t>(pos);
        const double frac = pos - idx;
        if (idx + 1 < pofSamples.size())
            return pofSamples[idx] * (1.0 - frac) + pofSamples[idx + 1] * frac;
        return pofSamples[idx];
    };

    const double pofMedian = p_boot(0.50);
    const double pofLo     = p_boot(CI_ALPHA / 2.0);
    const double pofHi     = p_boot(1.0 - CI_ALPHA / 2.0);
    const double pofMin    = p_boot(0);
    const double pofMax    = p_boot(1.0);

    #ifdef VERBOSE_OUTPUT
    std::cout << "        Bootstrap POF median --------------------> " << pofMedian << std::endl;
    std::cout << "        Bootstrap POF absolute interval [" << pofMin << ", " << pofMax << "]" << std::endl;
    std::cout << "        Bootstrap POF confidence interval [" << pofLo << ", " << pofHi << "]" << std::endl;
    #endif

    // 6) Decisión final (idéntica)
    double finalPOF = 1.0;
    if (pofMedian < 1.0) {
        finalPOF = pofMedian;
    }

    #ifdef VERBOSE_OUTPUT
    std::cout << "    Calculated Partial Occupancy Factor (POF) " << finalPOF << std::endl;
    #endif

    // ---------------------------------------------------------------------
    // 7) Apply correction
    // ---------------------------------------------------------------------
    if (finalPOF < 1.0)
    {
        double correctionFactor = 1 - finalPOF;

        #ifdef VERBOSE_OUTPUT
        std::cout << "    Applying correction with factor: " << correctionFactor << std::endl;
        #endif

        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(V())
        {
            DIRECT_MULTIDIM_ELEM(V(), n) = DIRECT_MULTIDIM_ELEM(V(), n) - DIRECT_MULTIDIM_ELEM(avgVolume(), n) * correctionFactor ;
        }
    }
    else
    {
        #ifdef VERBOSE_OUTPUT
        std::cout << "    No significant difference detected; skipping correction." << std::endl;
        #endif
    }

    // Store the final POF into the object
    partialOccupancyFactor = finalPOF;
}


// Utils methods ===================================================================
void ProgStatisticalMap::generateSideInfo()
{
    Xdim = XSIZE(V());
    Ydim = YSIZE(V());
    Zdim = ZSIZE(V());

    fn_out_avg_map = fn_oroot + "statsMap_avg.mrc";
    fn_out_std_map = fn_oroot + "statsMap_std.mrc";
    fn_out_median_map = fn_oroot + "statsMap_median.mrc";
    fn_out_mad_map = fn_oroot + "statsMap_mad.mrc";

    createRadiusMask();
}

void ProgStatisticalMap::createRadiusMask()
{
    ROI_mask.initZeros(Zdim, Ydim, Xdim);

    if (proteinMaskProvided)
    {
        Image<int> maskImage;
        maskImage.read(fn_mask);
        ROI_mask = maskImage();
    }
    else
    {
        if (protein_radius > 0) // If mas radius is provided
        {
            double radiusInPx = protein_radius / sampling_rate;

            // Directional radius along each direction
            double half_Xdim = (Xdim * 1.0) / 2;
            double half_Ydim = (Ydim * 1.0) / 2;
            double half_Zdim = (Zdim * 1.0) / 2;
            double uz;
            double uy;
            double ux;
            double uz2;
            double uz2y2;
            long n=0;

            for(size_t k=0; k<Zdim; ++k)
            {
                uz = k - half_Zdim;
                uz2 = uz*uz;
                
                for(size_t i=0; i<Ydim; ++i)
                {
                    uy = i - half_Ydim;
                    uz2y2 = uz2 + uy*uy;

                    for(size_t j=0; j<Xdim; ++j)
                    {
                        ux = j - half_Xdim;
                        ux = sqrt(uz2y2 + ux*ux);

                        if (ux < radiusInPx)
                        {
                            DIRECT_MULTIDIM_ELEM(ROI_mask,n) = 1;
                        }

                        ++n;
                    }
                }
            }
        }
        else // If no mask radius is provided, use full map
        {
            ROI_mask.initConstant(1);
        }
    }

    #ifdef DEBUG_OUTPUT_FILES
    Image<int> saveImage;
    std::string debugFileFn = fn_oroot + "ROI_mask.mrc";

    saveImage() = ROI_mask;
    saveImage.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
    saveImage.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
    saveImage.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
    saveImage.write(debugFileFn);

    std::cout << "    ROI mask saved at: " << debugFileFn << std::endl;
    #endif   
} 


double ProgStatisticalMap::median(std::vector<double> v) 
{
    if (v.empty()) {
        throw std::invalid_argument("Cannot compute median of an empty vector");
    }

    std::sort(v.begin(), v.end());
    size_t n = v.size();

    if (n % 2 == 1) {
        // Odd number of elements
        return static_cast<double>(v[n / 2]);
    } else {
        // Even number of elements
        return (static_cast<double>(v[n / 2 - 1]) + static_cast<double>(v[n / 2])) / 2.0;
    }
}

void ProgStatisticalMap::writeStatisticalMap() 
{
    avgVolume.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
    avgVolume.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
    avgVolume.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
    avgVolume.write(fn_out_avg_map);

    stdVolume.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
    stdVolume.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
    stdVolume.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
    stdVolume.write(fn_out_std_map);

    #ifdef VERBOSE_OUTPUT
    std::cout << "    Statistical map saved at: " << fn_out_avg_map << " and " << fn_out_std_map << std::endl;
    #endif
}

void ProgStatisticalMap::writeMedianMap() 
{
    medianMap.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
    medianMap.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
    medianMap.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
    medianMap.write(fn_out_median_map);

    #ifdef VERBOSE_OUTPUT
    std::cout << "    Median map saved at: " << fn_out_median_map << std::endl;
    #endif
}

void ProgStatisticalMap::writeMadMap() 
{
    MADMap.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
    MADMap.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
    MADMap.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
    MADMap.write(fn_out_mad_map);

    #ifdef VERBOSE_OUTPUT
    std::cout << "    MAD map saved at: " << fn_out_mad_map << std::endl;
    #endif
}

void ProgStatisticalMap::writeZscoresMap(FileName fnIn)
{
    if (fn_oroot.empty())
        throw std::runtime_error("Output root directory 'fn_oroot' is empty.");

    size_t lastSlashPos = fnIn.find_last_of("/\\");
    if (lastSlashPos == FileName::npos)
        lastSlashPos = static_cast<size_t>(-1);

    size_t lastDotPos = fnIn.find_last_of('.');
    if (lastDotPos == FileName::npos || lastDotPos <= lastSlashPos)
        lastDotPos = fnIn.size();

    FileName base = fnIn.substr(lastSlashPos + 1, lastDotPos - lastSlashPos - 1);

    const bool rootHasSep = (fn_oroot.back() == '/' || fn_oroot.back() == '\\');
    const FileName sep = rootHasSep ? "" : FileName("/");

    FileName fnOut;
    for (int counter = 0;; ++counter)
    {
        fnOut = (counter == 0)
            ? (fn_oroot + sep + base + "_Zscores.mrc")
            : (fn_oroot + sep + base + "_Zscores_" + std::to_string(counter) + ".mrc");

        std::ifstream test(fnOut);
        if (!test.good())
            break;
    }

    V_Zscores.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
    V_Zscores.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
    V_Zscores.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
    V_Zscores.write(fnOut);

    #ifdef VERBOSE_OUTPUT
    std::cout << "    Z-scores map saved at: " << fnOut << std::endl;
    #endif
}

void ProgStatisticalMap::writeWeightedMap(FileName fnIn) 
{
    size_t lastSlashPos = fnIn.find_last_of("/\\");
    size_t lastDotPos = fnIn.find_last_of('.');

    FileName newFileName = fnIn.substr(lastSlashPos + 1, lastDotPos - lastSlashPos - 1) + "_weighted.mrc";
    FileName fnOut = fn_oroot + (fn_oroot.back() == '/' || fn_oroot.back() == '\\' ? "" : "/") + newFileName;

    int counter = 1;
    while (std::ifstream(fnOut)) 
    {
        fnOut = fn_oroot + (fn_oroot.back() == '/' || fn_oroot.back() == '\\' ? "" : "/")
              + fnIn.substr(fnIn.find_last_of("/\\") + 1, fnIn.find_last_of('.') - fnIn.find_last_of("/\\") - 1)
              + "_weighted_" + std::to_string(counter++) + ".mrc";
    }

    V.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
    V.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
    V.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
    V.write(fnOut);
}

void ProgStatisticalMap::writeMask(FileName fnIn)
{
    size_t lastSlashPos = fnIn.find_last_of("/\\");
    size_t lastDotPos   = fnIn.find_last_of('.');

    const FileName baseName = fnIn.substr(
        lastSlashPos == FileName::npos ? 0 : lastSlashPos + 1,
        (lastDotPos == FileName::npos ? fnIn.size() : lastDotPos) -
        (lastSlashPos == FileName::npos ? 0 : lastSlashPos + 1)
    );

    const bool rootHasSep = !fn_oroot.empty() &&
                            (fn_oroot.back() == '/' || fn_oroot.back() == '\\');
    const FileName rootPrefix = fn_oroot + (rootHasSep ? "" : "/");

    FileName fn_out_coincident_mask = rootPrefix + baseName + "_coincidentMask.mrc";
    {
        int counter = 1;
        while (std::ifstream(fn_out_coincident_mask))
            fn_out_coincident_mask = rootPrefix + baseName + "_coincidentMask_" + std::to_string(counter++) + ".mrc";
    }

    FileName fn_out_different_mask = rootPrefix + baseName + "_differentMask.mrc";
    {
        int counter = 1;
        while (std::ifstream(fn_out_different_mask))
            fn_out_different_mask = rootPrefix + baseName + "_differentMask_" + std::to_string(counter++) + ".mrc";
    }

    FileName fn_out_different_mask_dilated = rootPrefix + baseName + "_differentMask_dilated.mrc";
    {
        int counter = 1;
        while (std::ifstream(fn_out_different_mask_dilated))
            fn_out_different_mask_dilated = rootPrefix + baseName + "_differentMask_dilated_" + std::to_string(counter++) + ".mrc";
    }

    {
        Image<int> saveMask;
        saveMask() = coincidentMask;
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
        saveMask.write(fn_out_coincident_mask);

        saveMask() = differentMask;
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
        saveMask.write(fn_out_different_mask);

        saveMask() = differentMask_dilated;
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_X, sampling_rate);
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_Y, sampling_rate);
        saveMask.MDMainHeader.setValue(MDL_SAMPLINGRATE_Z, sampling_rate);
        saveMask.write(fn_out_different_mask_dilated);
    }

    #ifdef VERBOSE_OUTPUT
    std::cout << "    Coincident mask saved at: " << fn_out_coincident_mask << std::endl;
    std::cout << "    Different  mask saved at: " << fn_out_different_mask << std::endl;
    #endif
}

void ProgStatisticalMap::calculateFSCoh()
{
    fscoh.fn_mapPool = fn_mapPool_statistical;
    fscoh.fn_oroot = fn_oroot;
    fscoh.sampling_rate = sampling_rate;

    #ifdef VERBOSE_OUTPUT
    std::cout << "\n---Calculate FSCoh---" << std::endl;
    #endif

    fscoh.run();

    #ifdef VERBOSE_OUTPUT
    std::cout << "FSCoh caluclated successfully!" << std::endl;
    #endif
}
